# Teacher dependency

The PResNet and HybridEncoder modules and their utility code come from [RT-DETR, rtdetrv2_pytorch](https://github.com/lyuwenyu/RT-DETR/tree/0e359ab8821311d31108c3956111bf261a556056/rtdetrv2_pytorch) by lyuwenyu, revision 0e359ab8821311d31108c3956111bf261a556056. They are distributed under the included Apache-2.0 LICENSE. The small src/core/__init__.py is a local registry stub for direct construction. No decoder or postprocessor is needed. The teacher's R50vd backbone and HybridEncoder load the matching tensors from the official COCO EMA checkpoint, remain in evaluation mode, and provide training-only features.

The student is built using timm and PyTorch. The Meta ConvNeXt V2 weights are subject to the upstream terms in [ConvNeXt-V2](https://github.com/facebookresearch/ConvNeXt-V2#license). No pretraining weights are included in the source archive.
