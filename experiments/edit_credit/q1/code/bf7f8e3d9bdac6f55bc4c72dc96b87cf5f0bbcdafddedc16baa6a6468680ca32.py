import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(
    x_ptr,
    y_ptr,
    B, C, H, W,
    CWH,  # C * W * H
    HW,   # H * W
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
    NUM_WT: tl.constexpr,
):
    # one program per (b, h); fixed unrolled loop over w-tiles and c-tiles
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H

    bh = b * CWH + h * W          # x[b,0,h,0] base
    byh = b * HW + h * W          # y[b,0,h,0] base

    offs_w = tl.arange(0, BLOCK_W)
    offs_c = tl.arange(0, BLOCK_C)

    for wt in tl.static_range(NUM_WT):
        w0 = wt * BLOCK_W
        m = tl.full((BLOCK_W,), float("-inf"), dtype=tl.float32)
        for c in tl.range(0, C, BLOCK_C):
            offs = bh + c * HW + w0 + offs_w[None, :]
            x2d = tl.load(x_ptr + offs)          # (BLOCK_C, BLOCK_W)
            m = tl.maximum(m, tl.max(x2d, 0))    # reduce over C axis
        m = tl.log2(m)
        tl.store(y_ptr + byh + w0 + offs_w, m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        y = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)

        # choose power-of-two tiles; W=1024 divisible by BLOCK_W
        BW = 32
        NW = W // BW
        BC = 4   # 4 channels * 32 w = 128 elems ~ 512B shared, well under limit
        grid = (B * H,)
        _max_log2_kernel[grid](
            x, y, B, C, H, W, C * W * H, H * W,
            BLOCK_W=BW, BLOCK_C=BC, NUM_WT=NW,
        )
        return y
