import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_linear_kernel(
    x1_ptr, x2_ptr, w_ptr, b_ptr, out_ptr,
    D1, D2, M, IN_F, HAS_BIAS,
    BLOCK_R: tl.constexpr, BLOCK_M: tl.constexpr,
):
    # combined[r, 0] = x1[r // D2]; combined[r, 1] = x2[r % D2]
    # out[r, m] = combined[r,0]*w[m,0] + combined[r,1]*w[m,1] + b[m]
    pid_r = tl.program_id(0)
    pid_m = tl.program_id(1)

    r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

    R = D1 * D2
    r_mask = r < R
    m_mask = m < M

    row = r // D2
    col = r % D2
    x1v = tl.load(x1_ptr + row, mask=r_mask, other=0.0)
    x2v = tl.load(x2_ptr + col, mask=r_mask, other=0.0)

    acc = tl.zeros((BLOCK_R, BLOCK_M), dtype=tl.float32)
    for k in range(IN_F):
        w = tl.load(w_ptr + m * IN_F + k, mask=m_mask, other=0.0)
        if k == 0:
            acc += x1v[:, None] * w[None, :]
        elif k == 1:
            acc += x2v[:, None] * w[None, :]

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
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        D1 = x1.numel()
        D2 = x2.numel()
        R = D1 * D2
        M = self.out_features
        out = torch.empty((R, M), device=x1.device, dtype=x1.dtype)
        _meshgrid_linear_kernel[(triton.cdiv(R, 32), triton.cdiv(M, 16))](
            x1, x2,
            self.linear.weight,
            self.linear.bias,
            out,
            D1, D2, M, self.in_features, 1 if self.bias_bool else 0,
            BLOCK_R=32, BLOCK_M=16,
        )
        return out
