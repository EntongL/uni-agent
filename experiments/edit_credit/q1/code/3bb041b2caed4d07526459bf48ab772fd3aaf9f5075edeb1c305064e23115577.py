import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_and_match(x_ptr, clamped_ptr, hit_ptr, min_value, mask_value, n_elem, BLOCK: tl.constexpr):
    # Tiled elementwise pass over the flattened input. For every element we compute
    #   clamped = max(x, min_value)              (torch.clamp_min)
    #   hit     = (clamped == mask_value)        (the masked_select predicate)
    # A fixed grid of 256 programs is launched; each program tiles its own chunk.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    start = pid * BLOCK
    end = tl.minimum(start + BLOCK, n_elem)
    for off in range(start, end, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        m = idx < n_elem
        v = tl.load(x_ptr + idx, mask=m, other=float('-inf'))
        c = tl.where(v < min_value, min_value, v)
        h = (c == mask_value)
        tl.store(clamped_ptr + idx, c, mask=m)
        tl.store(hit_ptr + idx, h, mask=m)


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
        clamped = torch.empty(n_elem, dtype=torch.float32, device=device)
        hit = torch.empty(n_elem, dtype=torch.bool, device=device)
        BLOCK = 1024
        grid = 256
        _clamp_and_match[(grid,)](xf, clamped, hit, min_value, mask_value, n_elem, BLOCK=BLOCK)
        # masked_select gathers the clamped values whose predicate is True, in order.
        return torch.masked_select(clamped, hit)


def get_inputs():
    batch_size = 32
    height, width = 32, 32
    return [torch.randn(batch_size, height, width)]


def get_init_inputs():
    return [0.0, -1.0]
