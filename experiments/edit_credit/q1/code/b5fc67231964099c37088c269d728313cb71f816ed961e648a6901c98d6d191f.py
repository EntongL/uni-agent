import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bilinear_kernel(x_ptr, out_ptr,
                      n, c, h, w, oh, ow,
                      BLOCK: tl.constexpr):
    # one program per (n, c) row-pair; loop over output rows and width tiles
    pid = tl.program_id(0)
    n_idx = pid // c
    c_idx = pid % c
    for out_y in range(oh):
        fy = (out_y + 0.5) * h / oh - 0.5
        fy = tl.maximum(tl.minimum(fy, h - 1), 0.0)
        src_y0 = fy.to(tl.float32).to(tl.int32)
        # guard against negative floor (fy>=0 already)
        src_y0 = tl.maximum(src_y0, 0)
        src_y1 = tl.minimum(src_y0 + 1, h - 1)
        wy = fy - src_y0
        for out_x0 in range(0, ow, BLOCK):
            out_x = out_x0 + tl.arange(0, BLOCK)
            mask = out_x < ow

            fx = (out_x + 0.5) * w / ow - 0.5
            fx = tl.maximum(tl.minimum(fx, w - 1), 0.0)
            src_x0 = fx.to(tl.int32)
            src_x0 = tl.maximum(src_x0, 0)
            src_x1 = tl.minimum(src_x0 + 1, w - 1)
            wx = fx - src_x0

            base = (n_idx * c + c_idx) * h * w
            v00 = tl.load(x_ptr + base + src_y0 * w + src_x0, mask=mask, other=0.0)
            v01 = tl.load(x_ptr + base + src_y0 * w + src_x1, mask=mask, other=0.0)
            v10 = tl.load(x_ptr + base + src_y1 * w + src_x0, mask=mask, other=0.0)
            v11 = tl.load(x_ptr + base + src_y1 * w + src_x1, mask=mask, other=0.0)

            top = v00 + (v01 - v00) * wx
            bot = v10 + (v11 - v10) * wx
            val = top + (bot - top) * wy

            out_base = (n_idx * c + c_idx) * oh * ow
            tl.store(out_ptr + out_base + out_y * ow + out_x, val, mask=mask)


@triton.jit
def _logsoftmax_kernel(x_ptr, out_ptr,
                        n, c, oh, ow,
                        BLOCK: tl.constexpr):
    # logsoftmax over dim=1 (channel). fixed grid loops over (n, py) tiles.
    total = n * oh
    num = tl.num_programs(0)
    pid = tl.program_id(0)
    while pid < total:
        py = pid % oh
        n_idx = pid // oh
        px = tl.arange(0, BLOCK)
        px_mask = px < ow
        base = n_idx * c * oh * ow + py * ow
        offs = tl.arange(0, BLOCK)
        c_mask = offs < c
        idx = base + px[None, :] + offs[:, None] * (oh * ow)
        vals = tl.load(x_ptr + idx,
                       mask=c_mask[:, None] & px_mask[None, :], other=float('-inf'))
        m = tl.max(vals, axis=0)
        exp = tl.exp(vals - m[None, :])
        s = tl.sum(exp, axis=0)
        res = vals - m[None, :] - tl.log(s)[None, :]
        tl.store(out_ptr + idx, res, mask=c_mask[:, None] & px_mask[None, :])
        pid += num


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
        _logsoftmax_kernel[(256,)](interp, out, n, c, oh, ow,
                                   BLOCK=c_pow, num_warps=4)
        return out
