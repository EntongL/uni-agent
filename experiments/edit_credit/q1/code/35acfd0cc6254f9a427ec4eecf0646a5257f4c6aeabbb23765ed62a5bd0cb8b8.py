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
    mask2d = mask_m[:, None] & mask_n[None, :]

    # Load tile of X: (BLOCK_M, BLOCK_N)
    x = tl.load(X_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask2d, other=float('-inf'))

    # Softmax along dim=1 (N dimension) within this tile
    # But we need full-row softmax. If N <= BLOCK_N, one tile covers the row.
    row_max = tl.max(x, axis=1)  # (BLOCK_M,)
    x_exp = tl.exp(x - row_max[:, None])
    row_sum = tl.sum(x_exp, axis=1)  # (BLOCK_M,)
    softmax_out = x_exp / row_sum[:, None]

    # PReLU: weight indexed by feature (n dimension)
    w = tl.load(W_ptr + offs_n, mask=mask_n, other=0.0)  # (BLOCK_N,)
    prelu_out = tl.where(softmax_out > 0, softmax_out, w[None, :] * softmax_out)

    tl.store(OUT_ptr + offs_m[:, None] * N + offs_n[None, :], prelu_out, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, num_classes, num_prelu_features):
        super().__init__()
        self.num_classes = num_classes
        self.num_prelu_features = num_prelu_features
        # Initialize PReLU weights same as nn.PReLU (all ones)
        self.prelu_weight = nn.Parameter(torch.ones(num_prelu_features))

    def forward(self, x):
        M, N = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        BLOCK_M = triton.next_power_of_2(M)
        BLOCK_N = triton.next_power_of_2(N)
        # Grid: (ceil(M/BLOCK_M), ceil(N/BLOCK_N)) but since BLOCK_M>=M and BLOCK_N>=N, grid=(1,1)
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _softmax_prelu_kernel[grid](
            x, self.prelu_weight, out,
            M, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
