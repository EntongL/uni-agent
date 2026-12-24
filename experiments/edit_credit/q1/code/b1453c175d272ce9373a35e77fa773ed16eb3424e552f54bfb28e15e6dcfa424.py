import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_rsqrt_kernel(X, Out, COLS: tl.constexpr):
    r = tl.program_id(0)
    vals = tl.load(X + r * COLS + tl.arange(0, COLS)).to(tl.float32)
    idx = tl.max(tl.arange(0, COLS) * (vals == tl.max(vals, 0)).to(vals.dtype), 0)
    out = tl.math.rsqrt(idx.to(tl.float32) + 1e-10)
    tl.store(Out + r, out)


class ModelNew(nn.Module):
    def __init__(self, num_inputs: int, dim: int = 1, keepdim: bool = True):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        rows, cols = x.shape
        out = torch.empty((rows, 1), dtype=x.dtype, device=x.device)
        _argmax_rsqrt_kernel[(rows,)](x, out, cols)
        return out
