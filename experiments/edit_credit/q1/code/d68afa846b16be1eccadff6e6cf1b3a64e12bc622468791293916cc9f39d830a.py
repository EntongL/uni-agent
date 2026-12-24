import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_softmax_prelu_kernel(X_ptr, W_ptr, OUT_ptr,
                                M, N,
                                BN: tl.constexpr):
    row_idx = tl.program_id(0)
    col_offs = tl.arange(0, BN)
    col_mask = col_offs < N

    row_base = row_idx * N

    # Load row: shape (BN,)
    x_row = tl.load(X_ptr + row_base + col_offs, mask=col_mask, other=float('-inf'))

    # Softmax along the row (axis=0 for 1D tensor)
    x_max = tl.max(x_row, axis=0)
    exp_x = tl.exp(x_row - x_max)
    exp_x_safe = tl.where(col_mask, exp_x, 0.0)
    x_sum = tl.sum(exp_x_safe, axis=0)
    sm = exp_x / x_sum

    # PReLU: out = max(0, sm) + w * min(0, sm)
    w = tl.load(W_ptr + col_offs, mask=col_mask, other=0.0)
    result = tl.maximum(sm, 0.0) + w * tl.minimum(sm, 0.0)

    # Store
    tl.store(OUT_ptr + row_base + col_offs, result, mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self, num_classes, num_prelu_features):
        super().__init__()
        self.prelu = nn.PReLU(num_prelu_features)

    def forward(self, x):
        M, N = x.shape
        x_c = x.contiguous()
        out = torch.empty_like(x_c)

        BN = triton.next_power_of_2(N)
        grid = (M,)
        _fused_softmax_prelu_kernel[grid](
            x_c, self.prelu.weight, out,
            M, N,
            BN=BN,
        )
        return out
