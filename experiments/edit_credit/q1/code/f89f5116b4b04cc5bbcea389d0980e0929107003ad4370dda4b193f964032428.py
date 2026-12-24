import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_upsample_not_kernel(
    src_ptr, out_ptr,
    N,      # output rows / cols (square upsample)
    invS,   # 1.0 / scale_factor
    C,
    H, W,   # source H, W
    BLOCK_N: tl.constexpr,
):
    pid_mn = tl.program_id(0)
    pid_c = tl.program_id(1)
    Np = tl.num_programs(0)
    M = Np // N

    rows = pid_mn // N
    r = pid_mn % N

    oc = tl.arange(0, BLOCK_N)

    # source float x coord for each output col
    xc = (oc.to(tl.float32) + 0.5) * invS - 0.5
    x0f = tl.floor(xc)
    x0 = x0f.to(tl.int32)
    xf = xc - x0f
    x1 = x0 + 1
    x0c = tl.where(x0 < 0, 0, tl.where(x0 > (W - 1), (W - 1), x0))
    x1c = tl.where(x1 < 0, 0, tl.where(x1 > (W - 1), (W - 1), x1))

    # source float y coord for this output row (scalar)
    y0f = (r.to(tl.float32) + 0.5) * invS - 0.5
    y0 = tl.floor(y0f).to(tl.int32)
    yf = y0f - tl.floor(y0f)
    y1 = y0 + 1
    y0c = tl.where(y0 < 0, 0, tl.where(y0 > (H - 1), (H - 1), y0))
    y1c = tl.where(y1 < 0, 0, tl.where(y1 > (H - 1), (H - 1), y1))

    # src[(m,c,y,x)] index = ((m*C + c)*H + y)*W + x
    srcrowoff = ((rows * C + pid_c) * H) * W
    # out[(m,c,r,col)] index = ((m*C + c)*N + r)*N + col
    outrowoff = ((rows * C + pid_c) * N + r) * N

    a00 = tl.load(src_ptr + srcrowoff + y0c * W + x0c)
    a01 = tl.load(src_ptr + srcrowoff + y0c * W + x1c)
    a10 = tl.load(src_ptr + srcrowoff + y1c * W + x0c)
    a11 = tl.load(src_ptr + srcrowoff + y1c * W + x1c)

    # torch bilinear order: top=a00*(1-xf)+a01*xf ; bot=a10*(1-xf)+a11*xf ; val=top*(1-yf)+bot*yf
    onex = 1.0 - xf
    oney = 1.0 - yf
    top = a00 * onex + a01 * xf
    bot = a10 * onex + a11 * xf
    val = top * oney + bot * yf

    res = tl.where(val != 0.0, 0.0, 1.0)

    tl.store(out_ptr + outrowoff + oc, res.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode, align_corners):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners

    def forward(self, x):
        M, C, H, W = x.shape
        So = float(self.scale_factor)
        N = int(round(H * So))
        x = x.contiguous()
        out = torch.empty((M, C, N, N), dtype=x.dtype, device=x.device)

        BLOCK_N = max(1, triton.next_power_of_2(W))
        grid = (M * N, C)
        _bilinear_upsample_not_kernel[grid](
            x, out,
            N, 1.0 / So, C, H, W,
            BLOCK_N=BLOCK_N,
        )
        return out
