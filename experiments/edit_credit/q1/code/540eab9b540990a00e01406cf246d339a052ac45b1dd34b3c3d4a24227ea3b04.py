import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(x_ptr, out_ptr, mean_ptr, N, H, W, C, BLOCK: tl.constexpr):
    n = tl.program_id(0)
    base = n * C * H * W
    acc = tl.zeros((C,), dtype=x_ptr.dtype.element_ty)
    for c in tl.range(0, C):
        total = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
        for h in tl.range(0, H):
            offs = tl.arange(0, BLOCK)
            v = tl.load(x_ptr + base + c * H * W + h * W + offs)
            total += v
        acc += tl.sum(total, axis=0)
    tl.store(out_ptr + n, acc / (H * W) + tl.load(mean_ptr))


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        batch, C, H, W = x.shape
        out = torch.empty((batch,), device=x.device, dtype=x.dtype)
        _flatten_mean_kernel[(batch,)](
            x, out, self.mean, batch, H, W, C, BLOCK=W
        )
        return out
