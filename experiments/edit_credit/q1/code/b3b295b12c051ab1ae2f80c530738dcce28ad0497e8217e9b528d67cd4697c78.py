import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_leaky_relu_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # Sum the entire (flattened) input, apply leaky_relu, broadcast the scalar.
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        val = tl.load(x_ptr + idx, mask=idx < N, other=0.0)
        acc += val
    s = tl.sum(acc)
    res = tl.where(s > 0, s, s * 0.01)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        tl.store(out_ptr + idx, res.to(out_ptr.dtype.element_ty), mask=idx < N)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        total = x.numel()
        out = torch.empty((total,), dtype=x.dtype, device=x.device)
        grid = (256,)
        _sum_leaky_relu_kernel[grid](x, out, total, BLOCK=1024)
        return out
