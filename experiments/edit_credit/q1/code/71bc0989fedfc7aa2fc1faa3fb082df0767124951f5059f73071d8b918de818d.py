import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_rsqrt_kernel(x_ptr, out_ptr,
                         M, N,
                         BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    base = x_ptr + pid * N
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    # tie-break lowest index (matches torch.argmax)
    x = tl.load(base + offs, mask=mask, other=float('-inf'))
    x = tl.where(mask, x, float('-inf'))
    max_val = tl.max(x, 0)
    idx = tl.argmax(x, 0)
    val = tl.rsqrt(max_val + 1e-10)
    tl.store(out_ptr + pid, val)


class ModelNew(nn.Module):
    def __init__(self, num_inputs: int, dim: int = 1, keepdim: bool = True):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, N = x.shape
        x = x.contiguous()
        out = torch.empty((M,), device=x.device, dtype=x.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        _argmax_rsqrt_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out.view(M, 1)
