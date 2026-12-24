import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_row_kernel(X_ptr, OUT_ptr,
                                N,
                                BLOCK_N: tl.constexpr):
    row_idx = tl.program_id(0)

    rn = tl.arange(0, BLOCK_N)
    mask_n = rn < N

    # Load full row
    x = tl.load(X_ptr + row_idx * N + rn, mask=mask_n, other=-float('inf'))

    # softmax along the row (N dimension)
    x_max = tl.max(x, 0)
    x_shifted = x - x_max
    x_exp = tl.exp(x_shifted)
    x_sum = tl.sum(x_exp, 0)
    softmax_out = x_exp / x_sum

    # sigmoid
    result = 1.0 / (1.0 + tl.exp(-softmax_out))

    tl.store(OUT_ptr + row_idx * N + rn, result, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        OUT = torch.empty_like(x)

        BLOCK_N = triton.next_power_of_2(N)
        if BLOCK_N < 2:
            BLOCK_N = 2

        grid = (M,)
        _softmax_sigmoid_row_kernel[grid](x, OUT, N, BLOCK_N=BLOCK_N)
        return OUT
