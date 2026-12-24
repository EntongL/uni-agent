import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bilinear_kernel(x_ptr, out_ptr,
                      n, c, h, w, oh, ow,
                      BLOCK: tl.constexpr):
    # one program per (n, c) row-pair; loop over output width
    pid = tl.program_id(0)
    n_idx = pid // c
    c_idx = pid % c
    for out_y in range(oh):
        for out_x0 in range(0, ow, BLOCK):
            out_x = out_x0 + tl.arange(0, BLOCK)
            mask = out_x < ow

            src_y0 = out_y * h // oh
            src_y1 = tl.minimum(src_y0 + 1, h - 1)
            src_x0 = out_x * w // ow
            src_x1 = tl.minimum(src_x0 + 1, w - 1)

            base = (n_idx * c + c_idx) * h * w
            v00 = tl.load(x_ptr + base + src_y0 * w + src_x0, mask=mask, other=0.0)
            v10 = tl.load(x_ptr + base + src_y1 * w + src_x0, mask=mask, other=0.0)
            v01 = tl.load(x_ptr + base + src_y0 * w + src_x1, mask=mask, other=0.0)
            v11 = tl.load(x_ptr + base + src_y1 * w + src_x1, mask=mask, other=0.0)

            fy = (out_y + 0.5) * h / oh - 0.5
            fy = tl.maximum(tl.minimum(fy, h - 1), 0.0)
            fx = (out_x + 0.5) * w / ow - 0.5
            fx = tl.maximum(tl.minimum(fx, w - 1), 0.0)

            top = v00 + (v10 - v00) * fx
            bot = v01 + (v11 - v01) * fx
            val = top + (bot - top) * fy

            out_base = (n_idx * c + c_idx) * oh * ow
            tl.store(out_ptr + out_base + out_y * ow + out_x, val, mask=mask)


@triton.jit
def _logsoftmax_kernel(x_ptr, out_ptr,
                        n, c, oh, ow,
                        BLOCK: tl.constexpr):
    # logsoftmax over dim=1 (channel). one program per (n, out_y, out_x)
    pid = tl.program_id(0)
    px = pid % ow
    tmp = pid // ow
    py = tmp % oh
    n_idx = tmp // oh

    base = n_idx * c * oh * ow + py * ow + px
    offs = tl.arange(0, BLOCK)
    mask = offs < c
    vals = tl.load(x_ptr + base + offs * (oh * ow), mask=mask, other=float('-inf'))
    m = tl.max(vals, axis=0)
    exp = tl.exp(vals - m)
    s = tl.sum(exp, axis=0)
    res = vals - m - tl.log(s)
    tl.store(out_ptr + base + offs * (oh * ow), res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, interpolation_scale_factor, mode, logsoftmax_dim):
        super().__init__()
        self.interpolation_scale_factor = interpolation_scale_factor
        self.mode = mode
        self.logsoftmax_dim = logsoftmax_dim

    def forward(self, x):
        n, c, h, w = x.shape
        scale = self.interpolation_scale_factor
        oh = int(round(h * scale))
        ow = int(round(w * scale))
        interp = torch.empty((n, c, oh, ow), device=x.device, dtype=x.dtype)
        out = torch.empty((n, c, oh, ow), device=x.device, dtype=x.dtype)

        BLOCK = 64
        grid = (n * c,)
        _bilinear_kernel[grid](x, interp, n, c, h, w, oh, ow, BLOCK=BLOCK, num_warps=4)

        c_pow = 1
        while c_pow < c:
            c_pow *= 2
        _logsoftmax_kernel[(n * oh * ow,)](interp, out, n, c, oh, ow,
                                            BLOCK=c_pow, num_warps=4)
        return out
