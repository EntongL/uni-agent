import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sinc_prelu_kernel(X_ptr, W_ptr, Y_ptr,
                       M, N,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    x = tl.load(X_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask2d, other=0.0)

    # torch.sinc(x) = sin(pi * x) / (pi * x), sinc(0) = 1
    pi_x = tl.math.pi * x
    # Use tl.where to handle x==0 case
    sinc_x = tl.where(x == 0, 1.0, tl.sin(pi_x) / pi_x)

    # Load PReLU weight for each column
    w = tl.load(W_ptr + offs_n, mask=mask_n, other=0.0)

    # PReLU: y = sinc_x if sinc_x > 0 else w * sinc_x
    result = tl.where(sinc_x > 0, sinc_x, w[None, :] * sinc_x)

    tl.store(Y_ptr + offs_m[:, None] * N + offs_n[None, :], result, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.prelu = nn.PReLU(in_features)

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_M = min(triton.next_power_of_2(M), 16)
        BLOCK_N = min(triton.next_power_of_2(N), 16)
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _sinc_prelu_kernel[grid](
            x, self.prelu.weight, y,
            M, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return y
