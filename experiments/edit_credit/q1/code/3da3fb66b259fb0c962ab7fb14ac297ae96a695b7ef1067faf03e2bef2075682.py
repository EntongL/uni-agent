import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(x_ptr, out_ptr, N, LOG2E, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask)
    x_max = tl.max(x, 0)
    # Stable softmax in log2 space to avoid underflow on the NPU.
    # p = exp((x - max) / log(2)) / sum_k exp((x_k - max) / log(2))
    e = tl.exp2((x - x_max) * LOG2E)
    s = tl.sum(e, 0)
    p = e / s
    r = tl.exp(p)
    tl.store(out_ptr + row * N + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        M, N = x.shape
        LOG2E = torch.log2(torch.tensor(torch.e, device=x.device, dtype=x.dtype))
        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_exp_kernel[(M,)](x, out, N, LOG2E, BLOCK_SIZE=BLOCK_SIZE)
        return out
