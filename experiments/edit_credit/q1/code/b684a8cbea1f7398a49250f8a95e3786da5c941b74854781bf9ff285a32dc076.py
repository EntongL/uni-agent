import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_gelu_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    base = X + row * N
    vals = tl.load(base + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
    mean = tl.sum(vals, axis=0) / N
    # GELU tanh approximation (default torch.nn.GELU uses this)
    inner = 0.7978845608028654 * (mean + 0.044715 * mean * mean * mean)
    tanh_val = 2.0 / (1.0 + tl.exp(-2.0 * inner)) - 1.0
    out = 0.5 * mean * (1.0 + tanh_val)
    tl.store(Out + row, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, 1), device=x.device, dtype=x.dtype)
        if N <= 128:
            _mean_gelu_kernel[(M,)](x, out, N, BLOCK_N=128)
        elif N <= 256:
            _mean_gelu_kernel[(M,)](x, out, N, BLOCK_N=256)
        elif N <= 512:
            _mean_gelu_kernel[(M,)](x, out, N, BLOCK_N=512)
        else:
            _mean_gelu_kernel[(M,)](x, out, N, BLOCK_N=1024)
        return out
