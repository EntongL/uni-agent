import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr,
                     B, C, H, W,
                     HWC, HW,
                     BLOCK_C: tl.constexpr,
                     BLOCK_W: tl.constexpr):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)

    base = x_ptr + pid0 * C * HWC
    c = tl.arange(0, BLOCK_C)
    w = pid1 * BLOCK_W + tl.arange(0, BLOCK_W)

    maxv = tl.full((BLOCK_C, BLOCK_W), float('-inf'), tl.float32)
    for h in range(H):
        offs = base + h * HW + c[:, None] * HW + w[None, :]
        v = tl.load(offs)
        maxv = tl.maximum(maxv, v)
    maxv = tl.max(maxv, 0)
    res = tl.math.log2(maxv)

    offs_out = out_ptr + pid0 * HW + w
    tl.store(offs_out, res)


def _max_log2(x, BLOCK_C, BLOCK_W):
    B, C, H, W = x.shape
    out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)
    HW = H * W
    HWC = H * W * C
    grid = (B, triton.cdiv(W, BLOCK_W))
    _max_log2_kernel[grid](x, out, B, C, H, W, HWC, HW,
                           BLOCK_C=BLOCK_C, BLOCK_W=BLOCK_W)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        return _max_log2(x, BLOCK_C=128, BLOCK_W=256)
