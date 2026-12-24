import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_cat_linear_kernel(
    x1_ptr, x2_ptr, w_ptr, b_ptr, out_ptr,
    dim1, dim2, out_features,
    BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr,
):
    # grid: (cdiv(R, BLOCK_R), cdiv(C, BLOCK_C))
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)

    R = dim1 * dim2
    C = out_features

    rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    r_mask = rows < R
    c_mask = cols < C

    # combined_grid[r, 0] = x1[r // dim2]; combined_grid[r, 1] = x2[r % dim2]
    r_idx = tl.where(r_mask, rows, 0)
    g0 = tl.load(x1_ptr + r_idx // dim2)
    g1 = tl.load(x2_ptr + r_idx % dim2)

    # weight shape: (out_features, in_features) ; in_features = 2
    # combined_grid @ weight.T = g0 * w[c,0] + g1 * w[c,1]
    w_base = w_ptr + cols[None, :] * 2
    w0 = tl.load(w_base + 0, mask=c_mask[None, :], other=0.0)
    w1 = tl.load(w_base + 1, mask=c_mask[None, :], other=0.0)

    acc = g0[:, None] * w0[None, :] + g1[:, None] * w1[None, :]

    # bias
    bias = tl.load(b_ptr + cols, mask=c_mask, other=0.0)
    acc = acc + bias[None, :]

    out = out_ptr + rows[:, None] * C + cols[None, :]
    tl.store(out, acc, mask=r_mask[:, None] & c_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_bool):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias_bool)
        self.in_features = in_features
        self.out_features = out_features
        self.bias_bool = bias_bool

    def forward(self, x1, x2):
        dim1 = x1.shape[0]
        dim2 = x2.shape[0]
        R = dim1 * dim2
        C = self.out_features

        out = torch.empty((R, C), dtype=x1.dtype, device=x1.device)

        w = self.linear.weight
        if self.bias_bool:
            b = self.linear.bias
        else:
            b = torch.zeros(C, dtype=x1.dtype, device=x1.device)

        BLOCK_R = 64
        BLOCK_C = 16
        grid = (triton.cdiv(R, BLOCK_R), triton.cdiv(C, BLOCK_C))
        _meshgrid_cat_linear_kernel[grid](
            x1, x2, w, b, out,
            dim1, dim2, C,
            BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C,
        )
        return out
