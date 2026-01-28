import torch
import torch.nn.functional as F
from .closure_prior import closure_prior_from_sketch, closure_confidence

def dice_loss(prob, target, eps=1e-6):
    num = 2.0 * (prob * target).sum(dim=(1,2,3))
    den = (prob + target).sum(dim=(1,2,3)) + eps
    return (1.0 - (num / den)).mean()

def casl_lite_loss(prob, sketch, lam=0.5, close_k=5):
    C = closure_prior_from_sketch(sketch, close_k=close_k)
    conf = closure_confidence(C).view(-1,1,1,1)

    leakage   = (prob * (1.0 - C)).mean(dim=(1,2,3))
    underfill = ((1.0 - prob) * C).mean(dim=(1,2,3))

    casl = (conf.squeeze() * (leakage + underfill)).mean()
    return lam * casl

def total_loss(logits, y, x, w_bce=1.0, w_dice=1.0, w_casl=0.5, close_k=5):
    prob = torch.sigmoid(logits)
    bce  = F.binary_cross_entropy_with_logits(logits, y)
    dice = dice_loss(prob, y)

    sketch = x[:, 3:4]  # channel 3 is sketch
    casl = casl_lite_loss(prob, sketch, lam=w_casl, close_k=close_k)

    loss = w_bce*bce + w_dice*dice + casl
    parts = {"bce": float(bce.item()), "dice": float(dice.item()), "casl": float(casl.item())}
    return loss, parts
