import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---- integer (exact) bilinear path: scale==1 ----
@triton.jit
def _nn_upsample_not_kernel(src_ptr, out_ptr, C, H, W, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_w = tl.program_id(2)
    y = tl.program_id(3)
    base = (pid * C + pid_c) * H * W + y * W
    x = pid_w * BLOCK_N + tl.arange(0, BLOCK_N)
    m = x < W
    a = tl.load(src_ptr + base + x, mask=m)
    tl.store(out_ptr + base + x, tl.where(a != 0.0, 0.0, 1.0), mask=m)


# ---- scale==2, align_corners=False: row-mean exact sign test, no lerp ambiguity ----
@triton.jit
def _bilinear2_not_kernel(src_ptr, out_ptr, C, H, W, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    pid_c = tl.program_id(1)
    r = tl.program_id(2)
    pid_w = tl.program_id(3)
    y0 = r // 2
    y1 = y0 + 1
    xb = pid_w * BLOCK_N + tl.arange(0, BLOCK_N)
    base0 = (pid * C + pid_c) * H * W + y0 * W
    base1 = base0 + W
    a00 = tl.load(src_ptr + base0 + xb)
    a01 = tl.load(src_ptr + base0 + xb + 1)
    a10 = tl.load(src_ptr + base1 + xb)
    a11 = tl.load(src_ptr + base1 + xb + 1)
    row0 = (a00 + a01) * 0.5
    row1 = (a10 + a11) * 0.5
    val = (row0 + row1) * 0.5
    outbase = (pid * C + pid_c) * (2 * H) * (2 * W) + r * (2 * W) + 2 * xb
    tl.store(out_ptr + outbase, tl.where(val != 0.0, 0.0, 1.0))


# ---- generic fallback: full lerp (used only for non scale-2) ----
@triton.jit
def _bilinear_generic_not_kernel(src_ptr, out_ptr, N, invS, C, H, W, BLOCK_N: tl.constexpr):
    pid_mn = tl.program_id(0)
    pid_c = tl.program_id(1)
    Np = tl.num_programs(0)
    M = Np // N
    rows = pid_mn // N
    r = pid_mn % N
    oc = tl.arange(0, BLOCK_N)
    xc = (oc.to(tl.float32) + 0.5) * invS - 0.5
    x0f = tl.floor(xc)
    x0 = x0f.to(tl.int32)
    xf = xc - x0f
    x1 = x0 + 1
    x0c = tl.where(x0 < 0, 0, tl.where(x0 > (W - 1), (W - 1), x0))
    x1c = tl.where(x1 < 0, 0, tl.where(x1 > (W - 1), (W - 1), x1))
    y0f = (r.to(tl.float32) + 0.5) * invS - 0.5
    y0 = tl.floor(y0f).to(tl.int32)
    yf = y0f - tl.floor(y0f)
    y1 = y0 + 1
    y0c = tl.where(y0 < 0, 0, tl.where(y0 > (H - 1), (H - 1), y0))
    y1c = tl.where(y1 < 0, 0, tl.where(y1 > (H - 1), (H - 1), y1))
    srcrowoff = ((rows * C + pid_c) * H) * W
    outrowoff = ((rows * C + pid_c) * N + r) * N
    a00 = tl.load(src_ptr + srcrowoff + y0c * W + x0c)
    a01 = tl.load(src_ptr + srcrowoff + y0c * W + x1c)
    a10 = tl.load(src_ptr + srcrowoff + y1c * W + x0c)
    a11 = tl.load(src_ptr + srcrowoff + y1c * W + x1c)
    onex = 1.0 - xf
    oney = 1.0 - yf
    top = a00 + (a01 - a00) * xf
    bot = a10 + (a11 - a10) * xf
    val = top + (bot - top) * yf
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
        x = x.contiguous()
        out = torch.empty((M, C, int(round(H * So)), int(round(W * So))),
                          dtype=x.dtype, device=x.device)
        if So == 1.0:
            BW = triton.next_power_of_2(W)
            _nn_upsample_not_kernel[(M, C, triton.cdiv(W, BW), H)](
                x, out, C, H, W, BLOCK_N=BW)
        elif So == 2.0:
            BW = triton.next_power_of_2(W)
            _bilinear2_not_kernel[(M, C, 2 * H, triton.cdiv(W, BW))](
                x, out, C, H, W, BLOCK_N=BW)
        else:
            N = int(round(H * So))
            BGN = max(1, triton.next_power_of_2(W))
            _bilinear_generic_not_kernel[(M * N, C)](
                x, out, N, 1.0 / So, C, H, W, BLOCK_N=BGN)
        return out
