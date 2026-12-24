import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sum_kernel(
    x_ptr,
    out_ptr,
    N,             # number of rows (elements along dim=1), e.g. 64
    S,             # number of trailing elements (128*128)
    stride_xn,     # stride between consecutive rows (N*S)
    stride_outn,   # stride between consecutive outputs (S)
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    base = x_ptr + row * stride_xn

    # Pass 1: global max over the N rows for this (i, j) column.
    m = tl.full([BLOCK], float("-inf"), dtype=tl.float32)
    for n in range(N):
        rowbase = base + n * S
        for s0 in range(0, S, BLOCK):
            offs = s0 + tl.arange(0, BLOCK)
            mask = offs < S
            x = tl.load(rowbase + offs, mask=mask, other=float("-inf")).to(tl.float32)
            m = tl.maximum(m, x)

    # Pass 2: sum of exp(x - m) over the N rows.
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for n in range(N):
        rowbase = base + n * S
        for s0 in range(0, S, BLOCK):
            offs = s0 + tl.arange(0, BLOCK)
            mask = offs < S
            x = tl.load(rowbase + offs, mask=mask, other=float("-inf")).to(tl.float32)
            acc += tl.where(mask, tl.exp(x - m), 0.0)

    # DIAGNOSTIC: store acc (should be ~ N = 64) to localize the failure.
    s0 = tl.program_id(1) * BLOCK
    offs = s0 + tl.arange(0, BLOCK)
    out_mask = offs < S
    tl.store(out_ptr + row * stride_outn + offs, acc, mask=out_mask)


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
            N,
            S,
            N * S,
            S,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out.view(B, H, W)
