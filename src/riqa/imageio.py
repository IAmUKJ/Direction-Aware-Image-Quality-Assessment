"""Image loading shared by every model so that all metrics see identical pixels."""
import numpy as np
import torch
from PIL import Image


def load_rgb(path, mult=32):
    """Load RGB image in [0,1] as CHW float tensor, center-cropped so H, W are multiples of `mult`.

    A-FINE's ViT-B/32 needs H, W divisible by 32. TID2013 / KADID-10k (512x384), CSIQ (512x512),
    PIPAL (288x288) and SRIQA-Bench (512x512) are unaffected; only some LIVE images get cropped by
    < 32 px. Every method (ours and baselines) receives the same cropped pixels.
    """
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    h, w = arr.shape[:2]
    H, W = (h // mult) * mult, (w // mult) * mult
    top, left = (h - H) // 2, (w - W) // 2
    arr = arr[top:top + H, left:left + W]
    return torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1)


def load_group(paths, mult=32):
    """Load a list of same-content images into one NCHW tensor (sizes must agree)."""
    ims = [load_rgb(p, mult) for p in paths]
    shapes = {tuple(x.shape) for x in ims}
    if len(shapes) != 1:
        # Rare size mismatch inside a content: crop everything to the common minimum.
        h = min(s[1] for s in shapes)
        w = min(s[2] for s in shapes)
        ims = [x[:, (x.shape[1] - h) // 2:(x.shape[1] - h) // 2 + h, (x.shape[2] - w) // 2:(x.shape[2] - w) // 2 + w]
               for x in ims]
    return torch.stack(ims)
