import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sum_kernel(
    x_ptr,
    out_ptr,
    N,            # number of rows along dim=1 (power of two)
    S,            # number of trailing elements
    stride_xn,    # stride between consecutive rows (N*S)
    stride_outn,  # stride between consecutive outputs (S)
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    base = x_ptr + row * stride_xn

    # tile over the S trailing elements to keep the per-program footprint small
    for s0 in range(0, S, BLOCK):
        offs_s = s0 + tl.arange(0, BLOCK)
        mask_s = offs_s < S
        offs_n = tl.arange(0, N)
        mask = offs_n[:, None] < N  # rows always valid; broadcast over cols

        # 2D block: [N, BLOCK] covering all rows for this tile
        ptrs = base + offs_n[:, None] * S + offs_s[None, :]
        x = tl.load(ptrs, mask=mask_s[None, :], other=float("-inf")).to(tl.float32)

        m = tl.max(x, axis=0)                 # [BLOCK]
        acc = tl.sum(tl.exp(x - m[None, :]), axis=0)  # [BLOCK]

        out = acc * (1.0 / N)
        tl.store(out_ptr + row * stride_outn + offs_s, out, mask=mask_s)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # x: (B, N, H, W)
        B, N, H, W = x.shape
        S = H * W
        out = torch.empty((B, S), device=x.device, dtype=x.dtype)

        BLOCK = 512
        _softmax_sum_kernel[(B,)](
            x,
            out,
            N,
            S,
            N * S,
            S,
            BLOCK=BLOCK,
            num_warps=8,
        )
        return out.view(B, H, W)
