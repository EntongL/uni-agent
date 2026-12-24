import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_abs_bias_flat(X_ptr, BIAS_ptr, OUT_ptr,
                       M,  # total output elements = BN * H_F * SPATIAL
                       H_F, SPATIAL,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < M

    # Decompose flat output index into (b, h, s)
    # out[b, h, s] where b in [0,BN), h in [0,H_F), s in [0,SPATIAL)
    # flat_out = b * (H_F * SPATIAL) + h * SPATIAL + s
    s = offs % SPATIAL
    tmp = offs // SPATIAL
    h = tmp % H_F
    b = tmp // H_F

    # x shape: (BN, 2*H_F, SPATIAL) effectively (last two dims flattened)
    # x[b, f, s] flat = b * (2*H_F*SPATIAL) + f * SPATIAL + s
    x_stride_b = 2 * H_F * SPATIAL

    idx_a = b * x_stride_b + h * SPATIAL + s
    idx_bv = b * x_stride_b + (h + H_F) * SPATIAL + s

    a = tl.load(X_ptr + idx_a, mask=mask)
    bv = tl.load(X_ptr + idx_bv, mask=mask)

    # GLU: a * sigmoid(bv)
    sig = 1.0 / (1.0 + tl.exp(-bv))
    glu_val = a * sig

    # abs
    abs_val = tl.abs(glu_val)

    # bias[h], bias shape (H_F, 1, 1) flattened to (H_F,)
    bias_val = tl.load(BIAS_ptr + h, mask=mask)

    out_val = abs_val + bias_val

    tl.store(OUT_ptr + offs, out_val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.half_f = in_features // 2
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        BN, F, H, W = x.shape
        H_F = self.half_f
        SPATIAL = H * W
        M = BN * H_F * SPATIAL

        out = torch.empty((BN, H_F, H, W), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(M, BLOCK_SIZE),)

        bias_flat = self.bias.reshape(-1)

        _glu_abs_bias_flat[grid](x, bias_flat, out,
                                 M, H_F, SPATIAL,
                                 BLOCK_SIZE=BLOCK_SIZE)
        return out
