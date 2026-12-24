import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X_ptr, OUT_ptr,
                    M, N,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    x = tl.load(X_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask2d, other=float('-inf'))

    # Online softmax: row-wise max then exp then sum
    row_max = tl.max(x, axis=1)  # [BLOCK_M]
    shifted = tl.where(mask2d, x - row_max[:, None], float('-inf'))
    exp_vals = tl.exp(shifted)
    row_sum = tl.sum(exp_vals, axis=1)  # [BLOCK_M]
    softmax_result = exp_vals / row_sum[:, None]

    tl.store(OUT_ptr + offs_m[:, None] * N + offs_n[None, :], softmax_result, mask=mask2d)


@triton.jit
def _prelu_kernel(X_ptr, W_ptr, OUT_ptr,
                  M, N,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    x = tl.load(X_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask2d, other=0.0)
    w = tl.load(W_ptr + offs_n, mask=mask_n, other=1.0)  # [BLOCK_N]

    # PReLU: y = x if x >= 0 else w_j * x  (per-column weight)
    pos_mask = x >= 0.0
    neg_contrib = w[None, :] * x
    result = tl.where(pos_mask, x, neg_contrib)

    tl.store(OUT_ptr + offs_m[:, None] * N + offs_n[None, :], result, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, num_classes, num_prelu_features):
        super().__init__()
        self.num_classes = num_classes
        self.num_prelu_features = num_prelu_features
        self.prelu_weight = nn.Parameter(torch.ones(num_prelu_features))

    def forward(self, x):
        M, N = x.shape
        x = x.contiguous()
        softmax_buf = torch.empty_like(x)
        out = torch.empty_like(x)

        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_M = triton.next_power_of_2(M)
        if BLOCK_M > 1024:
            BLOCK_M = 1024
        grid_m = (triton.cdiv(M, BLOCK_M),)

        _softmax_kernel[grid_m](x, softmax_buf, M, N,
                                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        _prelu_kernel[grid_m](softmax_buf, self.prelu_weight, out, M, N,
                              BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
