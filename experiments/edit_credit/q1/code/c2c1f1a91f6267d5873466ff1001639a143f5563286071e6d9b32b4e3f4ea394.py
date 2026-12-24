import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(X_ptr, OUT_ptr,
                            N,
                            BLOCK_N: tl.constexpr):
    row_idx = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    x_ptr = X_ptr + row_idx * N + cols
    # Load with other=0.0, we'll handle masking manually
    x = tl.load(x_ptr, mask=mask, other=float('-inf'))

    # Softmax: subtract max, exp, divide by sum
    x_max = tl.max(x, 0)
    exp_x = tl.exp(x - x_max)
    # Zero out masked positions (exp of -inf is 0 anyway, but be safe)
    exp_x = tl.where(mask, exp_x, 0.0)
    sum_exp = tl.sum(exp_x, 0)
    softmax_x = exp_x / sum_exp

    # Sigmoid
    result = tl.sigmoid(softmax_x)

    out_ptr = OUT_ptr + row_idx * N + cols
    tl.store(out_ptr, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        if x.dim() == 2:
            M, N = shape
            x_2d = x
        else:
            N = shape[-1]
            M = x.numel() // N
            x_2d = x.reshape(M, N)

        OUT_2d = torch.empty(M, N, dtype=x_2d.dtype, device=x_2d.device)
        BLOCK_N = triton.next_power_of_2(N)
        if BLOCK_N < 2:
            BLOCK_N = 2

        _softmax_sigmoid_kernel[(M,)](
            x_2d, OUT_2d,
            N,
            BLOCK_N=BLOCK_N,
        )

        if x.dim() == 2:
            return OUT_2d
        else:
            return OUT_2d.view(shape)
