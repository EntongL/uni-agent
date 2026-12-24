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
    BLOCK_C: tl.constexpr,
    BLOCK_W: tl.constexpr,
    NUM_WT: tl.constexpr,
):
    # one program per (b, h); static (fully unrolled) loop over w-tiles;
    # load full C dim at once as a 2D (BLOCK_C, BLOCK_W) tile, reduce over C.
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H

    bh = b * CWH + h * W          # x[b,0,h,0]
    byh = b * HW + h * W          # y[b,0,h,0]

    offs_c = tl.arange(0, BLOCK_C)
    offs_w = tl.arange(0, BLOCK_W)

    for wt in tl.static_range(NUM_WT):
        w0 = wt * BLOCK_W
        offs = bh + offs_c[:, None] * HW + w0 + offs_w[None, :]
        x2d = tl.load(x_ptr + offs)        # (BLOCK_C, BLOCK_W)
        m = tl.max(x2d, 0)                 # reduce over C -> (BLOCK_W,)
        m = tl.log2(m)
        tl.store(y_ptr + byh + w0 + offs_w, m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        y = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)

        BC = triton.next_power_of_2(C)   # 128
        BW = 32
        NW = W // BW                     # 32 unrolled iters
        grid = (B * H,)
        _max_log2_kernel[grid](
            x, y, B, C, H, W, C * W * H, H * W,
            BLOCK_C=BC, BLOCK_W=BW, NUM_WT=NW,
        )
        return y
