import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_logical_or_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    """Each program handles one row i. Loads row i and column i (transposed row).
    Computes relu(x[i,j]) OR relu(x[j,i]) -> out[i,j]."""
    row_idx = tl.program_id(0)

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # Load x[row_idx, 0:N]
    x_row = tl.load(X + row_idx * N + offs, mask=mask, other=0.0)
    # Load x[0:N, row_idx] which is x.transpose(0,1)[row_idx, :]
    x_col = tl.load(X + offs * N + row_idx, mask=mask, other=0.0)

    # relu
    relu_row = tl.maximum(x_row, 0.0)
    relu_col = tl.maximum(x_col, 0.0)

    # logical_or: non-zero means True
    result = (relu_row != 0.0) | (relu_col != 0.0)
    result_f32 = result.to(x_row.dtype)

    tl.store(Out + row_idx * N + offs, result_f32, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        # x shape: (batch_size, in_features) = (128, 128)
        # relu(x) then logical_or with transpose
        B, N = x.shape
        out = torch.empty_like(x)

        BLOCK_SIZE = triton.next_power_of_2(N)

        _relu_logical_or_kernel[(B,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)

        return out
