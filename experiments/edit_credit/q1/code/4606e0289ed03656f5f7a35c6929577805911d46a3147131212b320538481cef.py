import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pixshuffle_mean_kernel(
    Xp, Op,
    B, C, H, W, r, HR, WR,
    Crr2HW, HW, step_ch,
    TOTAL,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < TOTAL
    # decompose flat output index -> n, ho, wo  (out is [B,1,HR,WR], C_out=1 => flat contiguous)
    HWR = HR * WR
    n = offs // HWR
    rem = offs % HWR
    ho = rem // WR
    wo = rem % WR
    h = ho // r
    rho = ho % r
    w = wo // r
    ro = wo % r
    sub = rho * r + ro
    # input x[n, cb*r*r + sub, h, w]; offset = n*Crr2HW + (cb*r*r+sub)*HW + h*W + w
    base_no_cb = n * Crr2HW + sub * HW + h * W + w
    acc = tl.zeros((BLOCK_SIZE,), dtype=Xp.dtype.element_ty)
    for cb in tl.range(0, C):
        idx = base_no_cb + cb * step_ch
        val = tl.load(Xp + idx, mask=mask, other=0.0)
        acc += val
    acc = acc / C.to(acc.dtype)
    tl.store(Op + offs, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, upscale_factor):
        super().__init__()
        self.r = int(upscale_factor)

    def forward(self, x):
        r = self.r
        B, Cin, H, W = x.shape
        C = Cin // (r * r)
        HR = H * r
        WR = W * r
        HW = H * W
        Crr2HW = Cin * HW          # stride of n in input
        step_ch = (r * r) * HW     # stride between cb steps
        out_shape = (B, 1, HR, WR)
        out_dtype = x.dtype
        # accumulate in float32 for safety if needed; here element dtype fine but keep float32 acc path
        y = torch.empty(out_shape, device=x.device, dtype=out_dtype)
        TOTAL = B * HR * WR
        BLOCK_SIZE = 256
        grid = (triton.cdiv(TOTAL, BLOCK_SIZE),)
        _pixshuffle_mean_kernel[grid](
            x, y,
            B, C, H, W, r, HR, WR,
            Crr2HW, HW, step_ch,
            TOTAL,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y


def get_inputs():
    batch_size = 16
    channels = 16
    height = 16
    width = 16
    upscale_factor = 2
    return [torch.randn(batch_size, channels * upscale_factor**2, height, width)]


def get_init_inputs():
    return [2]
