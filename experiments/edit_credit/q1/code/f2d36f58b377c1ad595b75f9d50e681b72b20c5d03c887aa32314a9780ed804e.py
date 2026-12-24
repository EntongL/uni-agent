import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_argmax_kernel(x_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    # Compute the product of all elements, then apply torch.argmax to that
    # scalar. torch.prod returns a 0-dim tensor and torch.argmax of a 0-dim
    # tensor is always the index 0, so the result is a 0-dim int64 tensor 0.
    acc = tl.full((), 1.0, dtype=tl.float32)
    for start in range(0, n, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n
        v = tl.load(x_ptr + offs, mask=mask, other=1.0).to(tl.float32)
        acc = acc * tl.sum(v, axis=0)
    # argmax of a 0-dim tensor -> 0
    tl.store(out_ptr, 0)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n = x.numel()
        out = torch.empty((), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = 1024
        _prod_argmax_kernel[(1,)](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
