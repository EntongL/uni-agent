import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sinc_prelu_kernel(X, W, Y,
                       M, N,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    x_ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(x_ptrs, mask=mask2d, other=0.0)

    # torch.sinc(x) = sin(pi*x) / (pi*x), with sinc(0) = 1
    pi_val = 3.14159265358979323849
    pi_x = pi_val * x
    sin_pi_x = tl.sin(pi_x)
    sinc_x = tl.where(x == 0, 1.0, sin_pi_x / pi_x)

    # PReLU: y = sinc_x if sinc_x > 0 else w[n] * sinc_x
    w_ptrs = W + (pid_n * BLOCK_N + tl.arange(0, BLOCK_N))
    w_mask = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) < N
    w = tl.load(w_ptrs, mask=w_mask, other=0.0)
    w_bcast = w[None, :]
    result = tl.where(sinc_x > 0, sinc_x, w_bcast * sinc_x)

    y_ptrs = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, result, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.prelu = nn.PReLU(in_features)

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        BM = 16
        BN = 16
        grid_m = triton.cdiv(M, BM)
        grid_n = triton.cdiv(N, BN)
        _sinc_prelu_kernel[(grid_m, grid_n)](x, self.prelu.weight, y, M, N,
                                             BLOCK_M=BM, BLOCK_N=BN)
        return y
