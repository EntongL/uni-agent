import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(X_ptr, OUT_ptr,
                            M, N,
                            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = tl.arange(0, BLOCK_N)

    x_mask_m = rm < M
    x_mask_n = rn < N
    mask2d = x_mask_m[:, None] & x_mask_n[None, :]

    # Load full row (N must be <= BLOCK_N)
    x = tl.load(X_ptr + rm[:, None] * N + rn[None, :], mask=mask2d, other=-float('inf'))

    # softmax along dim=1 (N dimension, the entire row)
    x_max = tl.max(x, 1)
    x_shifted = x - x_max[:, None]
    x_exp = tl.exp(x_shifted)
    x_sum = tl.sum(x_exp, 1)
    softmax_out = x_exp / x_sum[:, None]

    # sigmoid
    result = 1.0 / (1.0 + tl.exp(-softmax_out))

    out_ptr = OUT_ptr + rm[:, None] * N + rn[None, :]
    tl.store(out_ptr, result, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        OUT = torch.empty_like(x)

        BLOCK_M = min(triton.next_power_of_2(M), 32)
        BLOCK_N = triton.next_power_of_2(N)

        grid = (triton.cdiv(M, BLOCK_M),)
        _softmax_sigmoid_kernel[grid](x, OUT, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return OUT
