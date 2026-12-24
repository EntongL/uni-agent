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
    BLOCK_S: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)

    b0 = pid_b * BLOCK_B
    d0 = pid_d * BLOCK_D

    b_off = b0 + tl.arange(0, BLOCK_B)
    d_off = d0 + tl.arange(0, BLOCK_D)
    s_off = tl.arange(0, BLOCK_S)

    b_mask = b_off < B
    d_mask = d_off < D
    s_mask = s_off < S

    # input x[b, s, d] contiguous; strides B*S, B, 1
    # layout [s, b, d] in-register for reduction over s (axis 0)
    xb = b_off[None, :, None] * S * D
    xs = s_off[:, None, None] * D
    xd = d_off[None, None, :]

    offs = xb + xs + xd
    m3d = s_mask[:, None, None] & b_mask[None, :, None] & d_mask[None, None, :]

    x = tl.load(x_ptr + offs, mask=m3d, other=0.0)  # [S, B, D] == t[s,b,d]

    if IS_P1:
        a = tl.where(x < 0.0, -x, x)  # |x| without builtin abs
        ssum = tl.sum(a, axis=0)  # [B, D]  norm over s for each (b,d)
        norm = ssum
    else:
        a = tl.where(x < 0.0, -x, x)
        log_abs = tl.where(a > 0.0, tl.log(a), 0.0)
        ssum = tl.sum(tl.exp(p * log_abs), axis=0)  # [B, D]
        log_norm = (1.0 / p) * tl.log(tl.where(ssum > 0.0, ssum, 1.0))
        norm = tl.exp(log_norm)

    safe_norm = tl.where(norm == 0.0, 1.0, norm)
    val = x / safe_norm[None, :, :]  # broadcast over s
    val = tl.where(norm[None, :, :] == 0.0, 0.0, val)

    # out[s, b, d] contiguous; strides B*D, D, 1
    o_off = s_off[:, None, None] * B * D + b_off[None, :, None] * D + d_off[None, None, :]
    tl.store(out_ptr + o_off, val, mask=m3d)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = float(p)

    def forward(self, x):
        B, S, D = x.shape
        out = torch.empty((S, B, D), device=x.device, dtype=x.dtype)

        BLOCK_S = triton.next_power_of_2(S)
        if BLOCK_S < 1:
            BLOCK_S = 1
        BLOCK_B = triton.next_power_of_2(B)
        if BLOCK_B < 1:
            BLOCK_B = 1
        BLOCK_D = triton.next_power_of_2(D)
        if BLOCK_D < 1:
            BLOCK_D = 1

        p = self.p
        is_p1 = (p > 1.0 - 1e-12) and (p < 1.0 + 1e-12)

        grid = (triton.cdiv(B, BLOCK_B), triton.cdiv(D, BLOCK_D))
        _transpose_normalize_kernel[grid](
            x, out,
            B, S, D,
            p,
            IS_P1=is_p1,
            BLOCK_S=BLOCK_S,
            BLOCK_B=BLOCK_B,
            BLOCK_D=BLOCK_D,
        )
        return out
