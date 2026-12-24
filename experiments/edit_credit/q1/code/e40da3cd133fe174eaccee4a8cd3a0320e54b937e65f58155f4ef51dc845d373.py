import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_roll_kernel(x_ptr, out_ptr, M: tl.constexpr, N: tl.constexpr,
                     shift: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = M * N
    mask = offs < total
    m = offs // N
    n = offs % N
    src_m = (m - shift + M) % M
    src_n = (n - shift + N) % N
    src = src_m * N + src_n
    x = tl.load(x_ptr + src, mask=mask, other=0.0)
    tl.store(out_ptr + offs, tl.exp(x), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        M, N = x.shape
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _exp_roll_kernel[grid](x, out, M=M, N=N, shift=self.shift_amount,
                               BLOCK=BLOCK)
        return out.contiguous()
