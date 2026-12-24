import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    R, M, IN_F, HAS_BIAS,
    BLOCK_R: tl.constexpr, BLOCK_M: tl.constexpr,
):
    # out[r, m] = sum_k x[r, k] * w[m, k] + b[m]
    pid_r = tl.program_id(0)
    pid_m = tl.program_id(1)

    r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

    r_mask = r < R
    m_mask = m < M

    acc = tl.zeros((BLOCK_R, BLOCK_M), dtype=tl.float32)
    for k in range(IN_F):
        x = tl.load(x_ptr + r * IN_F + k, mask=r_mask, other=0.0)
        w = tl.load(w_ptr + m * IN_F + k, mask=m_mask, other=0.0)
        acc += x[:, None] * w[None, :]

    if HAS_BIAS:
        bias = tl.load(b_ptr + m, mask=m_mask, other=0.0)
        acc += bias[None, :]

    out = acc.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + r[:, None] * M + m[None, :], out,
             mask=r_mask[:, None] & m_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_bool):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias_bool = bias_bool
        self.linear = nn.Linear(in_features, out_features, bias=bias_bool)

    def forward(self, x1, x2):
        grid = torch.meshgrid([x1, x2], indexing="ij")
        combined_grid = torch.cat(
            [grid[0].flatten().unsqueeze(1), grid[1].flatten().unsqueeze(1)], dim=1
        )
        combined = combined_grid.contiguous()
        R = combined.shape[0]
        M = self.out_features
        out = torch.empty((R, M), device=combined.device, dtype=combined.dtype)
        _linear_kernel[(triton.cdiv(R, 32), triton.cdiv(M, 16))](
            combined,
            self.linear.weight,
            self.linear.bias,
            out,
            R, M, self.in_features, 1 if self.bias_bool else 0,
            BLOCK_R=32, BLOCK_M=16,
        )
        return out
