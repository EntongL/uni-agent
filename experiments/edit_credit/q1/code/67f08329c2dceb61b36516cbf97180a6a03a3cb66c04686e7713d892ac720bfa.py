import torch
import torch.nn as nn
import triton
import triton.language as tl


_BLOCK = 128


@triton.jit
def _gt_tanh_kernel(x_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    val = tl.load(x_ptr + offs, mask=mask)
    r = val > 0.5
    sel = tl.where(r, 1.0, 0.0)
    # tanh(1.0) = 0.7615941762924194 ; tanh(0.0) = 0.0
    res = sel * 0.7615941762924194
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n = out.numel()
        if n == 0:
            return out
        _gt_tanh_kernel[(triton.cdiv(n, _BLOCK),)](x, out, n, _BLOCK)
        return out
