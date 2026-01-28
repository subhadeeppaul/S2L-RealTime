import torch
import torch.nn.functional as F

def _morph_close(x, k=5):
    pad = k // 2
    dil = F.max_pool2d(x, kernel_size=k, stride=1, padding=pad)
    ero = -F.max_pool2d(-dil, kernel_size=k, stride=1, padding=pad)
    return ero

def closure_prior_from_sketch(S, close_k=5):
    """
    S: (B,1,H,W) binary sketch in [0,1]
    Returns:
      C: (B,1,H,W) binary-ish region implied by sketch closure
    """
    S = S.clamp(0,1)

    # thicken slightly (helps bridge broken lines)
    Sd = F.max_pool2d(S, kernel_size=3, stride=1, padding=1)

    # close small gaps
    Sc = _morph_close(Sd, k=close_k)

    # crude fill proxy: blur then threshold
    blur = F.avg_pool2d(Sc, kernel_size=9, stride=1, padding=4)
    C = (blur > 0.05).float()
    return C

def closure_confidence(C):
    # if too tiny, avoid applying closure penalties
    area = C.mean(dim=(1,2,3))
    return (area > 0.01).float()
