import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_normalize_kernel(
    x_ptr, out_ptr,
    B, S, D,
    p,
    IS_P1: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_d = tl.program_id(1)

    s0 = pid_s * BLOCK_S
    d0 = pid_d * BLOCK_D

    s_off = s0 + tl.arange(0, BLOCK_S)
    d_off = d0 + tl.arange(0, BLOCK_D)
    b_off = tl.arange(0, BLOCK_B)

    s_mask = s_off < S
    d_mask = d_off < D
    b_mask = b_off < B

    # input x[b, s, d] contiguous; strides B*S, B, 1
    xb = b_off[:, None, None] * S * D
    xs = s_off[None, :, None] * D
    xd = d_off[None, None, :]

    offs = xb + xs + xd
    m3d = b_mask[:, None, None] & s_mask[None, :, None] & d_mask[None, None, :]

    x = tl.load(x_ptr + offs, mask=m3d, other=0.0)

    absx = tl.abs(x)

    if IS_P1:
        # L1: |x|**1 = |x|, ssum**(1/1) = ssum
        ssum = tl.sum(absx, axis=0)  # [S, D]
        norm = ssum
    else:
        # general Lp via exp(p*log|x|); guarded so x==0 -> contributes 0
        log_abs = tl.where(absx > 0.0, tl.log(absx), 0.0)
        ssum = tl.sum(tl.exp(p * log_abs), axis=0)  # [S, D]
        log_norm = (1.0 / p) * tl.log(tl.where(ssum > 0.0, ssum, 1.0))
        norm = tl.exp(log_norm)

    safe_norm = tl.where(norm == 0.0, 1.0, norm)
    val = x / safe_norm[None, :, :]
    val = tl.where(norm[None, :, :] == 0.0, 0.0, val)

    # out[s, b, d] contiguous; strides B*D, D, 1
    o_off = s_off[None, :, None] * B * D + b_off[:, None, None] * D + d_off[None, None, :]
    tl.store(out_ptr + o_off, val, mask=m3d)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = float(p)

    def forward(self, x):
        B, S, D = x.shape
        out = torch.empty((S, B, D), device=x.device, dtype=x.dtype)

        BLOCK_S = 16
        BLOCK_D = 16
        BLOCK_B = triton.next_power_of_2(B)
        if BLOCK_B < 1:
            BLOCK_B = 1

        grid = (triton.cdiv(S, BLOCK_S), triton.cdiv(D, BLOCK_D))
        _transpose_normalize_kernel[grid](
            x, out,
            B, S, D,
            self.p,
            IS_P1=(abs(self.p - 1.0) < 1e-12),
            BLOCK_B=BLOCK_B,
            BLOCK_S=BLOCK_S,
            BLOCK_D=BLOCK_D,
        )
        return out
