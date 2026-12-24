import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_rsqrt_kernel(X, Out, N, keepdim, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    # load the full row of N elements
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    vals = tl.load(X + row * N + cols, mask=mask, other=-float('inf'))
    max_val = tl.max(vals)
    # argmax: index of first max
    eq = (vals == max_val) & mask
    # index of first true
    idx = tl.min(tl.where(eq, cols, N))
    result = tl.rsqrt(idx.to(tl.float32) + 1e-10)
    if keepdim:
        tl.store(Out + row * 1, result)
    else:
        tl.store(Out + row, result)


class ModelNew(nn.Module):
    def __init__(self, num_inputs: int, dim: int = 1, keepdim: bool = True):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        rows = x.shape[0]
        n = x.shape[1]
        out_shape = (rows, 1) if self.keepdim else (rows,)
        out = torch.empty(out_shape, dtype=torch.float32, device=x.device)
        BLOCK = 128
        _argmax_rsqrt_kernel[(rows,)](x, out, n, self.keepdim, BLOCK=BLOCK)
        return out
