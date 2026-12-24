import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def kernel(x_ptr, out_ptr, M, N, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    if pid >= M:
        return
    base = x_ptr + pid * N
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(base + cols, mask=mask, other=float("-inf")).to(tl.float32)
    ex = tl.exp(x)
    ex = tl.where(mask, ex, 0.0)
    denom = tl.sum(ex, 0)
    out = tl.exp(ex / denom)
    tl.store(out_ptr + pid * N + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        source = x.contiguous()
        M, N = source.shape
        output = torch.empty_like(source)
        grid = (256,)
        BLOCK_N = max(16, triton.next_power_of_2(N))
        kernel[grid](source, output, M, N, BLOCK_N=BLOCK_N)
        return output
