import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_rsqrt_kernel(X, Out, N_COLS: tl.constexpr):
    row = tl.program_id(0)
    x = tl.load(X + row * N_COLS + tl.arange(0, N_COLS))
    idx = tl.argmax(x, 0)
    result = tl.rsqrt(idx.to(x.dtype) + 1e-10)
    tl.store(Out + row, result)


class ModelNew(nn.Module):
    def __init__(self, num_inputs: int, dim: int = 1, keepdim: bool = True):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape[0], 1, device=x.device, dtype=x.dtype)
        grid = (x.shape[0],)
        _argmax_rsqrt_kernel[grid](x, out, x.shape[1])
        return out
