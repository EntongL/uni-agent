import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_row_kernel(X_ptr, OUT_ptr,
                        N,
                        BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    x = tl.load(X_ptr + row * N + offs_n, mask=mask_n, other=float('-inf'))

    x_max = tl.max(x, 0)
    x_shifted = x - x_max
    x_exp = tl.exp(x_shifted)
    x_sum = tl.sum(x_exp, 0)
    result = x_exp / x_sum

    tl.store(OUT_ptr + row * N + offs_n, result, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.detach(x)
        M, N = x.shape
        x_contig = x.contiguous()
        out = torch.empty_like(x_contig)

        BLOCK_N = triton.next_power_of_2(N)

        grid = (M,)
        _softmax_row_kernel[grid](
            x_contig, out,
            N,
            BLOCK_N=BLOCK_N,
        )
        return out
