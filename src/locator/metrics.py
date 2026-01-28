import torch

@torch.no_grad()
def dice_iou(pred, target, eps=1e-6):
    """
    pred, target: (B,1,H,W) binary {0,1}
    Returns mean Dice and IoU over batch
    """
    pred = pred.float()
    target = target.float()

    inter = (pred * target).sum(dim=(1,2,3))
    union = pred.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3))

    dice = (2 * inter + eps) / (union + eps)
    iou  = (inter + eps) / (union - inter + eps)

    return dice.mean().item(), iou.mean().item()

