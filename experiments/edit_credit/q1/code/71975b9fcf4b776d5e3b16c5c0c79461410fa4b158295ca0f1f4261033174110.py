import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pass1_transpose_accum_kernel(x_ptr, y_ptr, norm_ptr,
                                  B, S, D, p,
                                  BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr):
    # program axis 0 = b (a contiguous X slice). For this b:
    #   y[s, b, d] = x[b, s, d]           (transpose of dims 0,1)
    #   norm[s, d] += |x[b, s, d]|^p      (partial Lp power sum over b)
    b = tl.program_id(0)
    offs_s = tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, BLOCK_D)
    s_mask = offs_s < S
    d_mask = offs_d < D
    mask = s_mask[:, None] & d_mask[None, :]

    base = b * S * D
    x_val = tl.load(x_ptr + base + offs_s[:, None] * D + offs_d[None, :],
                    mask=mask, other=0.0).to(tl.float32)

    # store transposed value into y[s, b, d]
    tl.store(y_ptr + offs_s[:, None] * (B * D) + b * D + offs_d[None, :],
             x_val.to(y_ptr.dtype.element_ty), mask=mask)

    # accumulate |x|^p into norm[s, d]  (|x|^p = exp2(p * log2(|x|)))
    absx = tl.abs(x_val)
    absx = tl.where(absx > 0.0, absx, 1.0)
    powv = tl.exp2(tl.log2(absx) * p)
    tl.atomic_add(norm_ptr + offs_s[:, None] * D + offs_d[None, :],
                  powv, mask=mask)


@triton.jit
def _pass2_normalize_kernel(y_ptr, norm_ptr,
                            B, S, D, p,
                            BLOCK_B: tl.constexpr):
    # program axis 0 = s, axis 1 = d. Column = the B entries y[:, s, d].
    s = tl.program_id(0)
    d = tl.program_id(1)
    offs_b = tl.arange(0, BLOCK_B)
    b_mask = offs_b < B

    y_val = tl.load(y_ptr + s * (B * D) + offs_b * D + d,
                    mask=b_mask, other=0.0).to(tl.float32)
    sp = tl.load(norm_ptr + s * D + d).to(tl.float32)

    # denom = sp^(1/p) = exp2(log2(sp) / p)
    sp = tl.maximum(sp, 1e-30)
    denom = tl.exp2(tl.log2(sp) / p)
    y_val = y_val / denom

    tl.store(y_ptr + s * (B * D) + offs_b * D + d,
             y_val.to(y_ptr.dtype.element_ty), mask=b_mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = p

    def forward(self, x):
        B, S, D = x.shape
        y = torch.empty((S, B, D), dtype=x.dtype, device=x.device)
        norm = torch.zeros((S, D), dtype=x.dtype, device=x.device)

        p = float(self.p)

        # Pass 1: transpose into y and accumulate per-(s,d) Lp power sum over b.
        # X[b, s, d] slice for fixed b is contiguous in (s, d) -> vectorized 2D tile.
        BLOCK_S = 16
        BLOCK_D = 16
        _pass1_transpose_accum_kernel[(B,)](x, y, norm, B, S, D, p,
                                            BLOCK_S=BLOCK_S, BLOCK_D=BLOCK_D)

        # Pass 2: divide each column y[:, s, d] by its Lp norm.
        BLOCK_B = triton.next_power_of_2(B)
        _pass2_normalize_kernel[(S, D)](y, norm, B, S, D, p, BLOCK_B=BLOCK_B)
        return y
