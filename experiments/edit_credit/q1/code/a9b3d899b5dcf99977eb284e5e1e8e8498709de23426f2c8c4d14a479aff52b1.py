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
):
    # one program per (b, h); load full C dim at once, reduce over C axis
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H

    bh = b * CWH + h * W          # x[b,0,h,0] base
    byh = b * HW + h * W          # y[b,0,h,0] base

    offs_c = tl.arange(0, BLOCK_C)
    offs_w = tl.arange(0, BLOCK_W)

    for wt in tl.range(0, W // BLOCK_W):
        w0 = wt * BLOCK_W
        # (BLOCK_C, BLOCK_W) tile: [c, w]
        offs = bh + offs_c[:, None] * HW + w0 + offs_w[None, :]
        x2d = tl.load(x_ptr + offs)
        m = tl.max(x2d, 0)        # reduce over C -> (BLOCK_W,)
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
        grid = (B * H,)
        _max_log2_kernel[grid](
            x, y, B, C, H, W, C * W * H, H * W,
            BLOCK_C=BC, BLOCK_W=BW,
        )
        return y
