import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_prelu_kernel(X_ptr, W_ptr, OUT_ptr,
                          M, N,
                          BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_2d = mask_m[:, None] & mask_n[None, :]

    x = tl.load(X_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask_2d, other=float('-inf'))

    # softmax along dim=1 (N dimension)
    x_max = tl.max(x, 1)
    x_exp = tl.exp(x - x_max[:, None])
    x_sum = tl.sum(x_exp, 1)
    softmax_x = x_exp / x_sum[:, None]

    # PReLU: weight_i * x if x < 0 else x, weight indexed by feature (n)
    w = tl.load(W_ptr + offs_n, mask=mask_n, other=0.0)
    prelu_x = tl.where(softmax_x > 0, softmax_x, w[None, :] * softmax_x)

    tl.store(OUT_ptr + offs_m[:, None] * N + offs_n[None, :], prelu_x, mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self, num_classes, num_prelu_features):
        super().__init__()
        self.num_classes = num_classes
        self.num_prelu_features = num_prelu_features
        # PReLU weight parameter (learnable), initialized to 1.0 like nn.PReLU
        self.prelu_weight = nn.Parameter(torch.ones(num_prelu_features))

    def forward(self, x):
        M, N = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        BLOCK_M = triton.next_power_of_2(M)
        BLOCK_N = triton.next_power_of_2(N)
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _softmax_prelu_kernel[grid](x, self.prelu_weight, out, M, N,
                                    BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
