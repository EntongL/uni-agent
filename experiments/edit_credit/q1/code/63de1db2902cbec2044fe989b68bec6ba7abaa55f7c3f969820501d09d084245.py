import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(X_ptr, OUT_ptr,
                            M, N,
                            BLOCK_N: tl.constexpr):
    row_idx = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    x_ptr = X_ptr + row_idx * N + cols
    x = tl.load(x_ptr, mask=mask)

    # softmax along dim=1 (N dimension)
    x_max = tl.max(x, axis=0)
    x_shifted = x - x_max
    x_exp = tl.exp(x_shifted)
    x_sum = tl.sum(x_exp, axis=0)
    softmax_out = x_exp / x_sum

    # sigmoid elementwise
    sigmoid_out = 1.0 / (1.0 + tl.exp(-softmax_out))

    out_ptr = OUT_ptr + row_idx * N + cols
    tl.store(out_ptr, sigmoid_out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        OUT = torch.empty_like(x)

        BLOCK_N = triton.next_power_of_2(N)

        _softmax_sigmoid_kernel[(M,)](
            x, OUT,
            M, N,
            BLOCK_N=BLOCK_N,
        )
        return OUT
