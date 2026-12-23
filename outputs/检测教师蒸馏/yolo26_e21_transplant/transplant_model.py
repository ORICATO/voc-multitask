"""Single E21 backbone with the original, three-scale FCOS or transplanted YOLO detector."""
from copy import deepcopy
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from voc_heads.detection import DetectionHead, LevelOutput, _target_tensors
from voc_heads.geometry import VOC_CLASSES
from voc_heads.model import MultiTaskHeads


VOC_COCO = (4, 1, 14, 8, 39, 5, 2, 15, 56, 19, 60, 16, 17, 3, 0, 58, 18, 57, 6, 62)
ALIASES = {"aeroplane": "airplane", "motorbike": "motorcycle", "diningtable": "dining table",
           "pottedplant": "potted plant", "sofa": "couch", "tvmonitor": "tv"}


def _course_pyramid(neck, features):
    lateral = [op(x) for op, x in zip(neck.lateral, features[1:])]
    for i in (1, 0):
        lateral[i] = lateral[i] + F.interpolate(lateral[i + 1], size=lateral[i].shape[-2:], mode="nearest")
    return [op(x) for op, x in zip(neck.smooth, lateral)]


class ThreeLevelFCOS(DetectionHead):
    def __init__(self, source):
        nn.Module.__init__(self)
        for name in ("lateral", "smooth", "class_tower", "box_tower", "classifier", "regressor", "center"):
            setattr(self, name, deepcopy(getattr(source, name)))
        self.scales = nn.Parameter(source.scales[:3].detach().clone())
        # Course assign_points requires four finite edges. All possible distances in a validated
        # image canvas fall below the third edge, hence the third interval is open above 128.
        self.boundaries = (64, 128, 1e20, 1e30)

    def forward(self, features):
        result = []
        for i, x in enumerate(_course_pyramid(self, features)):
            cf, bf = self.class_tower(x), self.box_tower(x)
            distance = F.softplus(self.regressor(bf).float() * self.scales[i].float()).clamp_min(1e-6)
            result.append(LevelOutput(self.classifier(cf), distance * (8 << i), self.center(bf)))
        return tuple(result)

    @staticmethod
    def _course_levels(levels):
        # Empty grids let the unmodified course loss and NMS retain exactly their original
        # ordering, padding, positive normalization and tie rules. No P6/P7 modules or sites.
        empty = LevelOutput(*(x[:, :, :0, :0] for x in levels[-1]))
        return (*levels, empty, empty)

    def losses(self, outputs, targets, geometry):
        return super().losses(self._course_levels(outputs), targets, geometry)

    def predict(self, outputs, geometry, **kwargs):
        return super().predict(self._course_levels(outputs), geometry, **kwargs)


def _class_map(teacher):
    names = [teacher.names[i] for i in range(len(teacher.names))]
    if len(names) != 80:
        raise ValueError("An 80-class COCO YOLO26l donor is required")
    # A pure architecture rebuild before a strict deployment-state load has numeric names.
    if names != list(map(str, range(80))):
        if [names[i] for i in VOC_COCO] != [ALIASES.get(n, n) for n in VOC_CLASSES]:
            raise ValueError("Donor class names disagree with the canonical VOC/COCO mapping")
    return VOC_COCO


def _single_branch_head(teacher):
    source = teacher.model[23]
    if (len(teacher.model) != 24 or source.nc != 80 or source.reg_max != 1
            or list(source.f) != [16, 19, 22] or source.cv2 is None or source.cv3 is None
            or list(source.stride.tolist()) != [8, 16, 32]):
        raise ValueError("Expected the unfused YOLO26l P3/P4/P5 detection head")
    mapping = _class_map(teacher)
    head = deepcopy(source)
    head.end2end = False
    for name in ("one2one_cv2", "one2one_cv3"):
        if hasattr(head, name):
            delattr(head, name)
    for scale, tower in enumerate(head.cv3):
        prior = source.cv3[scale][-1]
        if prior.weight.shape != (80, 256, 1, 1) or prior.bias is None:
            raise ValueError("Unexpected YOLO26l classifier projection")
        # No random initialization or RNG consumption: keep copied projection and replace both tensors.
        projection = tower[-1]
        projection.out_channels = len(mapping)
        projection.weight = nn.Parameter(prior.weight.detach()[list(mapping)].clone())
        projection.bias = nn.Parameter(prior.bias.detach()[list(mapping)].clone())
    head.nc = len(mapping)
    head.no = head.nc + 4 * head.reg_max
    head.shape = None
    head.anchors = head.stride.new_empty(0)
    head.strides = head.stride.new_empty(0)
    head.export = False
    head.xyxy = False
    return head


def _adapter(c_in, c_out):
    projection = nn.Conv2d(c_in, c_out, 1)
    if c_in == c_out:
        with torch.no_grad():
            nn.init.dirac_(projection.weight)
            projection.bias.zero_()
    return projection


def _graph(modules, saved, previous):
    for op in modules:
        source = op.f
        if isinstance(source, list):
            value = [previous if i == -1 else saved[i] for i in source]
        else:
            value = previous if source == -1 else saved[source]
        previous = op(value)
        saved[op.i] = previous
    return [saved[i] for i in (16, 19, 22)]


class YOLODetector(nn.Module):
    def __init__(self, arm, original, teacher):
        super().__init__()
        self.course_neck = arm == "head"
        if self.course_neck:
            self.lateral = deepcopy(original.lateral)
            self.smooth = deepcopy(original.smooth)
            channels = ((128, 256), (128, 512), (128, 512))
        else:
            self.neck = nn.ModuleList(deepcopy(op) for op in teacher.model[11:23])
            channels = ((256, 512), (512, 512), (1024, 512))
        self.adapters = nn.ModuleList(_adapter(i, o) for i, o in channels)
        self.detect = _single_branch_head(teacher)
        self.criterion = None

    def _apply(self, fn):
        super()._apply(fn)
        for name in ("stride", "strides", "anchors"):
            setattr(self.detect, name, fn(getattr(self.detect, name)))
        self.detect.shape = None
        self.criterion = None
        return self

    def route(self, taps):
        if self.course_neck:
            return taps
        return _graph(self.neck, dict(zip((4, 6, 10), taps)), taps[-1])

    def with_taps(self, features):
        inputs = _course_pyramid(self, features) if self.course_neck else features[1:]
        taps = [op(x) for op, x in zip(self.adapters, inputs)]
        return self.detect(self.route(taps)), taps

    def forward(self, features):
        return self.with_taps(features)[0]

    def loss(self, raw, samples):
        from ultralytics.utils.loss import v8DetectionLoss

        device = raw["boxes"].device
        if self.criterion is None:
            # Only the small public interface consumed in v8.4.30, with no second registered model.
            wrapper = SimpleNamespace(parameters=self.parameters, model=[self.detect],
                                      args=SimpleNamespace(box=7.5, cls=.5, dfl=1.5))
            self.criterion = v8DetectionLoss(wrapper, tal_topk=10)
        indices, labels, coords = [], [], []
        for i, sample in enumerate(samples):
            h, w = sample["geometry"].canvas_size
            boxes, classes = _target_tensors(sample, device)
            size = boxes[:, 2:] - boxes[:, :2]
            norm = boxes.new_tensor([w, h, w, h])
            coords.append(torch.cat((boxes[:, :2] + .5 * size, size), 1) / norm)
            indices.append(classes.new_full((len(classes),), i))
            labels.append(classes - 1)
        if raw["boxes"].shape[0] != len(samples):
            raise ValueError("Each image requires one set of annotations")
        targets = dict(batch_idx=torch.cat(indices), cls=torch.cat(labels), bboxes=torch.cat(coords))
        loss, _ = self.criterion(raw, targets)
        return loss.sum() / len(samples)

    @torch.no_grad()
    def predict(self, outputs, geometry, score_threshold=.05, nms_iou=.60):
        from ultralytics.utils.nms import non_max_suppression

        decoded, _ = outputs
        # Official NMS rewrites XYWH in place. Keep the native outputs available for replay.
        rows = non_max_suppression(decoded.float().clone(), conf_thres=score_threshold, iou_thres=nms_iou,
                                   nc=20, max_det=100, end2end=False, max_time_img=10.)
        if len(rows) != len(geometry):
            raise ValueError("Geometry batch mismatch")
        result = []
        for row, geo in zip(rows, geometry):
            boxes = geo.boxes_to_original(row[:, :4])
            valid = boxes.isfinite().all(dim=1) & (boxes[:, 2:] > boxes[:, :2]).all(dim=1)
            result.append(dict(boxes=boxes[valid], scores=row[valid, 4], labels=row[valid, 5].long() + 1))
        return result


class Heads(MultiTaskHeads):
    def __init__(self, base, detector):
        nn.Module.__init__(self)
        self.classification = base.classification
        self.segmentation = base.segmentation
        self.detection = detector


class Transplant(nn.Module):
    def __init__(self, arm, base, teacher):
        super().__init__()
        self.arm = arm
        self.backbone = base.backbone
        if arm == "base":
            detector = base.heads.detection
        elif arm == "fcos3":
            detector = ThreeLevelFCOS(base.heads.detection)
        else:
            detector = YOLODetector(arm, base.heads.detection, teacher)
        self.heads = Heads(base.heads, detector)
        self.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def features(self, images):
        return self.backbone(images)

    def forward(self, images, geometry):
        return self.heads(self.features(images), geometry)

    def predict(self, outputs, geometry, **kwargs):
        return self.heads.predict(outputs, geometry, **kwargs)

    def detect_train(self, features):
        detector = self.heads.detection
        if isinstance(detector, YOLODetector):
            return detector.with_taps(features)
        return detector(features), None

    def detection_loss(self, raw, samples):
        detector = self.heads.detection
        if isinstance(detector, YOLODetector):
            return detector.loss(raw, samples)
        # Original FCOS already normalizes across positives in the entire microbatch.
        return sum(detector.losses(raw, samples, [s["geometry"] for s in samples]).values())

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        self.heads.classification.eval()
        self.heads.segmentation.eval()
        for op in self.heads.detection.modules():
            if isinstance(op, nn.modules.batchnorm._BatchNorm):
                op.eval()
        return self

    def configure_training(self, epoch):
        if not isinstance(epoch, int) or epoch < 1:
            raise ValueError("Epoch is one-based")
        self.requires_grad_(False)
        if self.arm == "base":
            self.eval()
            return []
        self.train()
        det = self.heads.detection
        groups = []
        if isinstance(det, ThreeLevelFCOS):
            params = [p for n, p in det.named_parameters() if epoch > 1 or not n.startswith(("lateral.", "smooth."))]
            groups.append(dict(params=params, lr=3e-5))
        else:
            groups.append(dict(params=list(det.adapters.parameters()), lr=3e-4 if epoch == 1 else 1e-4))
            if epoch > 1:
                groups.append(dict(params=[p for n, p in det.named_parameters() if not n.startswith("adapters.")],
                                   lr=3e-5))
        for group in groups:
            for p in group["params"]:
                p.requires_grad_(True)
        return groups


def build_model(arm, base, teacher):
    """Build from a loaded E21. Frozen backbone/classification/segmentation are reused by reference."""
    if arm not in {"base", "fcos3", "head", "neck", "neck_kd"}:
        raise ValueError(f"Unknown transplant arm {arm}")
    if arm in {"head", "neck", "neck_kd"} and teacher is None:
        raise ValueError("YOLO detector construction requires the unfused YOLO26l architecture")
    return Transplant(arm, base, teacher)


@torch.no_grad()
def verify_transfer(teacher, model, image):
    """Compare donor and graft at identical intermediate features, before vocabulary-dependent NMS."""
    det = model.heads.detection
    if not isinstance(det, YOLODetector):
        raise ValueError("Only YOLO arms have transferred tensors")
    mapping = _class_map(teacher)
    donor = teacher.model[23]
    device = next(teacher.parameters()).device
    if next(det.detect.parameters()).device != device:
        raise ValueError("Move donor and graft to the same device before verification")
    modes = {op: op.training for root in (teacher, model) for op in root.modules()}
    report = {}
    def check(name, old, new):
        torch.testing.assert_close(old, new, rtol=2e-5, atol=3e-5, msg=lambda m: f"{name}: {m}")
        report[name] = float((old - new).abs().max())

    try:
        model.eval()
        teacher.eval()
        x = image.unsqueeze(0) if image.ndim == 3 else image
        cache = {}
        ref_inputs = _graph(teacher.model[:23], cache, x.to(device=device, dtype=torch.float32))
        if det.course_neck:
            inputs = ref_inputs
        else:
            inputs = det.route([cache[i] for i in (4, 6, 10)])
            for i, a, b in zip((16, 19, 22), ref_inputs, inputs):
                check(f"neck_{i}", a, b)
        for i in range(3):
            old, new = donor.cv3[i][-1], det.detect.cv3[i][-1]
            for name in ("weight", "bias"):
                if not torch.equal(getattr(new, name), getattr(old, name)[list(mapping)]):
                    raise ValueError(f"VOC channel transfer differs at level {i}, {name}")
        # Compare Detect on identical inputs, independent of any neck-equivalence tolerance.
        a = donor.forward_head(inputs, **donor.one2many)
        b = det.detect.forward_head(inputs, **det.detect.one2many)
        check("box_logits", a["boxes"], b["boxes"])
        check("voc_logits", a["scores"][:, list(mapping)], b["scores"])
        return dict(passed=True, max_abs=report, voc_to_coco=list(mapping), branches="one2many",
                    stride=det.detect.stride.tolist(), reg_max=det.detect.reg_max)
    finally:
        for op, was_training in modes.items():
            op.training = was_training
