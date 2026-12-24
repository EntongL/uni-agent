import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sum_kernel(
    x_ptr,
    out_ptr,
    S,             # number of trailing elements (128*128)
    stride_xn,     # stride between consecutive rows (N*S)
    stride_outn,   # stride between consecutive outputs (S)
    N: tl.constexpr,     # number of rows (elements along dim=1), e.g. 64
    BLOCK: tl.constexpr,
):
    # One program handles one (batch, tile-of-S) block and the full N (dim=1).
    row = tl.program_id(0)
    s0 = tl.program_id(1) * BLOCK

    offs_n = tl.arange(0, N)            # [N]
    offs_s = s0 + tl.arange(0, BLOCK)   # [BLOCK]
    s_mask = offs_s < S

    # 2-D load of the full (N, BLOCK) tile: x[n, s].
    x = tl.load(
        x_ptr + row * stride_xn + offs_n[:, None] * S + offs_s[None, :],
        mask=s_mask[None, :],
        other=float("-inf"),
    ).to(tl.float32)

    # Softmax over dim=1 (the N axis) then sum over dim=1.
    m = tl.max(x, axis=0)                       # [BLOCK]
    e = tl.exp(x - m[None, :])                  # [N, BLOCK]
    out = tl.sum(e, axis=0) * (1.0 / N)         # [BLOCK]

    tl.store(out_ptr + row * stride_outn + offs_s, out, mask=s_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # x: (B, N, H, W)
        B, N, H, W = x.shape
        S = H * W
        out = torch.empty((B, S), device=x.device, dtype=x.dtype)

        BLOCK = 1024
        grid = (B, triton.cdiv(S, BLOCK))
        _softmax_sum_kernel[grid](
            x,
            out,
            S,
            N * S,
            S,
            N=N,
            BLOCK=BLOCK,
            num_warps=8,
        )
        return out.view(B, H, W)
