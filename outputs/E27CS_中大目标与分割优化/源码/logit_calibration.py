from refine_seg import penalties
from semantic_prior import build_prior


def segment_logits(ctx, cfg):
    if cfg["source"] == "refinement":
        prior = penalties(ctx)[cfg["kind"]]
    else:
        prior = build_prior(ctx)[cfg["kind"]]
    scores = ctx.restored.clone()
    scores[1:] -= cfg["penalty"]*prior[:,None,None]
    scores += cfg["boost"]*ctx.box_boost
    scores[0] += cfg["background"]
    return scores
