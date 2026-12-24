import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(
    x_ptr,
    y_ptr,
    B, C, H, W,
    HW,   # H * W
    CWH,  # C * W * H
    W2,   # W * H
    BLOCK_C: tl.constexpr,
):
    # one program per (b, h); for each w, reduce over C via a 1D strided vector
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H

    bh = b * CWH + h * W          # x[b,0,h,0]
    byh = b * HW + h * W          # y[b,0,h,0]

    offs_c = tl.arange(0, BLOCK_C)
    for w in tl.range(0, W):
        base = bh + w
        # x[b, c, h, w] = base + c * W2 ; 1D vector over c (strided)
        vals = tl.load(x_ptr + base + offs_c * W2)   # (BLOCK_C,)
        m = tl.max(vals, 0)
        tl.store(y_ptr + byh + w, tl.log2(m))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        y = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)

        BC = triton.next_power_of_2(C)   # 128
        grid = (B * H,)
        _max_log2_kernel[grid](
            x, y, B, C, H, W, H * W, C * W * H, W * H,
            BLOCK_C=BC,
        )
        return y
