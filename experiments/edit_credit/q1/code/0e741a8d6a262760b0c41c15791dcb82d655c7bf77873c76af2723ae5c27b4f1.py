import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _softmax_prelu_fused_kernel(X_ptr, W_ptr, OUT_ptr,
                                M, N,
                                BLOCK_N: tl.constexpr):
    row_idx = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    # Load one full row
    x_row = tl.load(X_ptr + row_idx * N + offs_n, mask=mask_n, other=float('-inf'))

    # Softmax over the row (N dimension)
    x_max = tl.max(x_row, 0)
    x_exp = tl.exp(x_row - x_max)
    x_sum = tl.sum(x_exp, 0)
    softmax_row = x_exp / x_sum

    # PReLU: load weight vector
    w = tl.load(W_ptr + offs_n, mask=mask_n, other=0.0)
    # PReLU(x) = x if x >= 0 else w * x
    result = tl.where(softmax_row >= 0, softmax_row, w * softmax_row)

    tl.store(OUT_ptr + row_idx * N + offs_n, result, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, num_classes, num_prelu_features):
        super().__init__()
        self.prelu = nn.PReLU(num_prelu_features)
        self.num_classes = num_classes
        self.num_prelu_features = num_prelu_features

    def forward(self, x):
        M, N = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        grid = (M,)
        _softmax_prelu_fused_kernel[grid](
            x, self.prelu.weight, out,
            M, N,
            BLOCK_N=BLOCK_N,
        )
        return out
