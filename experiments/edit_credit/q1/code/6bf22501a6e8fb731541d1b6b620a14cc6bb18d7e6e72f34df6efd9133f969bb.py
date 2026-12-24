import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_prelu_kernel(X_ptr, W_ptr, OUT_ptr,
                          M, N,
                          BLOCK_M: tl.constexpr,
                          BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_2d = mask_m[:, None] & mask_n[None, :]

    # Load full row tile: (BLOCK_M, BLOCK_N) where BLOCK_N >= N
    x = tl.load(X_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask_2d, other=float('-inf'))

    # Softmax along dim=1 (N dimension) - BLOCK_N covers full N
    x_max = tl.max(x, axis=1)  # shape (BLOCK_M,)
    x_exp = tl.exp(x - x_max[:, None])
    x_sum = tl.sum(x_exp, axis=1)  # shape (BLOCK_M,)
    softmax_out = x_exp / x_sum[:, None]

    # PReLU: out = max(0, x) + w * min(0, x)
    w = tl.load(W_ptr + offs_n, mask=mask_n, other=0.0)  # shape (BLOCK_N,)

    pos = tl.maximum(softmax_out, 0.0)
    neg = tl.minimum(softmax_out, 0.0)
    result = pos + w[None, :] * neg

    # Store
    out_ptrs = OUT_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, result, mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self, num_classes, num_prelu_features):
        super().__init__()
        self.prelu = nn.PReLU(num_prelu_features)
        self.num_classes = num_classes
        self.num_prelu_features = num_prelu_features

    def forward(self, x):
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_M = min(triton.next_power_of_2(M), 64)
        grid = (triton.cdiv(M, BLOCK_M),)
        _softmax_prelu_kernel[grid](
            x, self.prelu.weight, out,
            M, N,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
        )
        return out
