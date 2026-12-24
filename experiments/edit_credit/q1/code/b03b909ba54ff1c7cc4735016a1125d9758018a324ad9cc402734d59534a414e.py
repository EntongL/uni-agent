import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad1d_cos_kernel(X, OUT,
                      PL, PR,
                      PADVAL,
                      M, W,
                      BLOCK_M: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_w = tl.program_id(1)
    off_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    off_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    x_idx = off_w - PL
    m_ok = (off_m < M)[:, None]
    w_ok = (off_w < (W + PL + PR))[None, :]
    valid = (m_ok & w_ok) & ((x_idx >= 0) & (x_idx < W))[None, :]

    val = tl.load(X + off_m[:, None] * W + x_idx[None, :],
                  mask=valid, other=0.0)
    val = tl.where(valid, val, PADVAL)
    res = tl.cos(val)
    tl.store(OUT + off_m[:, None] * (W + PL + PR) + off_w[None, :], res,
             mask=m_ok & w_ok)


class ModelNew(nn.Module):
    def __init__(self, padding_size, padding_value):
        super().__init__()
        self.pad_left = int(padding_size[0])
        self.pad_right = int(padding_size[1])
        self.pad_value = float(padding_value)

    def forward(self, x):
        M, W = x.shape
        PL, PR = self.pad_left, self.pad_right
        W_out = W + PL + PR
        out = torch.empty((M, W_out), device=x.device, dtype=x.dtype)
        BLOCK_M = 16
        BLOCK_W = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(W_out, BLOCK_W))
        _pad1d_cos_kernel[grid](x, out, PL, PR, self.pad_value, M, W,
                                BLOCK_M=BLOCK_M, BLOCK_W=BLOCK_W)
        return out
