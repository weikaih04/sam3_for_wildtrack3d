import torch


def masks_to_boxes(masks):
    """Boolean [..., H, W] -> normalized xyxy with exclusive upper edges + validity.

    Empty masks return zero boxes. A one-pixel mask has positive width/height.
    No union across objects: overlaps and object identity are preserved.
    """
    masks = masks.bool()
    h, w = masks.shape[-2:]
    xs = torch.arange(w, device=masks.device)
    ys = torch.arange(h, device=masks.device)
    cols, rows = masks.any(-2), masks.any(-1)
    valid = cols.any(-1)
    x0 = torch.where(cols, xs, w).amin(-1)
    y0 = torch.where(rows, ys, h).amin(-1)
    x1 = torch.where(cols, xs + 1, 0).amax(-1)
    y1 = torch.where(rows, ys + 1, 0).amax(-1)
    boxes = torch.stack((x0 / w, y0 / h, x1 / w, y1 / h), -1)
    return torch.where(valid[..., None], boxes, 0), valid


def valid_boxes(boxes):
    return (torch.isfinite(boxes).all(-1) & (boxes >= 0).all(-1)
            & (boxes <= 1).all(-1) & (boxes[..., 2:] > boxes[..., :2]).all(-1))


def aligned_giou(a, b):
    """Aligned normalized xyxy; safe for empty targets (caller masks them out)."""
    a, b = a.float(), b.float()
    intersection = (torch.minimum(a[..., 2:], b[..., 2:])
                    - torch.maximum(a[..., :2], b[..., :2])).clamp(min=0).prod(-1)
    area_a = (a[..., 2:] - a[..., :2]).clamp(min=0).prod(-1)
    area_b = (b[..., 2:] - b[..., :2]).clamp(min=0).prod(-1)
    union = area_a + area_b - intersection
    enclosing = (torch.maximum(a[..., 2:], b[..., 2:])
                 - torch.minimum(a[..., :2], b[..., :2])).clamp(min=0).prod(-1)
    return (intersection / torch.where(union > 0, union, 1)
            - (enclosing - union) / torch.where(enclosing > 0, enclosing, 1))
