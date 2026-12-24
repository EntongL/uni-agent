import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _count_clamped_equal(x_ptr, count_ptr, min_value, mask_value, n_elem, BLOCK: tl.constexpr):
    # Count how many elements equal the mask value after clamping up to min_value.
    total = tl.zeros((), dtype=tl.float32)
    for base in range(0, n_elem, BLOCK):
        offs = base + tl.arange(0, BLOCK)
        m = offs < n_elem
        v = tl.load(x_ptr + offs, mask=m, other=float('-inf'))
        c = tl.where(v < min_value, min_value, v)
        hit = (c == mask_value).to(tl.float32)
        total += tl.sum(hit)
    tl.store(count_ptr, total)


@triton.jit
def _scatter_clamped_equal(x_ptr, out_ptr, count_ptr, min_value, mask_value, n_elem, BLOCK: tl.constexpr):
    # Gather the clamped values equal to the mask value, in ascending source order.
    for base in range(0, n_elem, BLOCK):
        offs = base + tl.arange(0, BLOCK)
        m = offs < n_elem
        v = tl.load(x_ptr + offs, mask=m, other=float('-inf'))
        c = tl.where(v < min_value, min_value, v)
        hit = (c == mask_value).to(tl.float32)
        # exclusive scan of hit within the tile -> source-order rank of each hit
        rank = tl.cumsum(hit) - hit
        before = tl.load(count_ptr) - tl.sum(hit)  # hits in earlier tiles
        dst = before + rank
        w = m & (hit > 0)
        tl.store(out_ptr + dst, c, mask=w)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        min_value = float(self.min_value)
        mask_value = float(self.mask_value)
        device = x.device
        n_elem = int(x.numel())
        xf = x.reshape(-1).float()
        cap = n_elem
        out = torch.empty(cap, dtype=torch.float32, device=device)
        count = torch.empty(1, dtype=torch.float32, device=device)
        BLOCK = 1024
        _count_clamped_equal[(1,)](xf, count, min_value, mask_value, n_elem, BLOCK=BLOCK)
        _scatter_clamped_equal[(1,)](xf, out, count, min_value, mask_value, n_elem, BLOCK=BLOCK)
        total = int(count.item())
        if total <= 0:
            return out[:0]
        return out[:total]


def get_inputs():
    batch_size = 32
    height, width = 32, 32
    return [torch.randn(batch_size, height, width)]


def get_init_inputs():
    return [0.0, -1.0]
