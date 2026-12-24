import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(X_ptr, OUT_ptr,
                            N: tl.constexpr,
                            BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    offsets_n = tl.arange(0, BLOCK_N)
    mask_n = offsets_n < N

    # Load full row (N is constexpr, so we know exact size)
    x_row = tl.load(X_ptr + pid_m * N + offsets_n, mask=mask_n, other=float('-inf'))

    # Softmax: subtract max, exp, normalize
    x_max = tl.max(x_row, axis=0)
    shifted = tl.where(mask_n, x_row - x_max, float('-inf'))
    x_exp = tl.exp(shifted)
    x_sum = tl.sum(x_exp, axis=0)
    softmax_out = x_exp / x_sum

    # Sigmoid
    result = tl.sigmoid(softmax_out)

    tl.store(OUT_ptr + pid_m * N + offsets_n, result, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x_shape = x.shape
        M, N = x.shape[0], x.shape[1]
        x_2d = x.reshape(M, N).contiguous()
        out = torch.empty(M, N, device=x.device, dtype=x.dtype)

        BLOCK_N = triton.next_power_of_2(N)
        grid = (M,)
        _softmax_sigmoid_kernel[grid](x_2d, out, N=N, BLOCK_N=BLOCK_N)

        return out.reshape(x_shape)
