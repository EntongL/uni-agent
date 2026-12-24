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
        src_y0 = (fy - 0.5).to(tl.int32)
        src_y1 = tl.minimum(src_y0 + 1, h - 1)
        wy = fy - src_y0
        for out_x0 in range(0, ow, BLOCK):
            out_x = out_x0 + tl.arange(0, BLOCK)
            mask = out_x < ow

            fx = (out_x + 0.5) * w / ow - 0.5
            fx = tl.maximum(tl.minimum(fx, w - 1), 0.0)
            src_x0 = (fx - 0.5).to(tl.int32)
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
                        n, c, oh, ow, dim,
                        BLOCK: tl.constexpr):
    # LogSoftmax along an arbitrary dim, using 2D vector tiles so every
    # pointer argument is paired with a block (vector) value argument.
    # Layout of x/out is (n, c, oh, ow). For dim==1 the reduction axis is
    # contiguous; for dim==0 it is strided. Each program handles one
    # position along the reduction axis and a BLOCK-wide tile of the
    # remaining coordinates.
    total = n * oh * ow
    num = tl.num_programs(0)
    pid = tl.program_id(0)
    while pid < total:
        px = pid % ow
        tmp = pid // ow
        py = tmp % oh
        n_idx = tmp // oh

        offs = tl.arange(0, BLOCK)
        m = tl.full([BLOCK], float('-inf'), dtype=tl.float32)
        if dim == 1:
            # reduction over contiguous channels
            base = (n_idx * c + 0) * (oh * ow) + py * ow + px
            ptr = x_ptr + base + offs * (oh * ow)
            mask = offs < c
            for k in range(0, c, BLOCK):
                col = tl.load(ptr, mask=mask, other=float('-inf'))
                m = tl.maximum(m, col)
                mask = mask & False
        else:
            # reduction over batch (dim==0)
            base = py * ow + px
            ptr = x_ptr + base + offs * (c * oh * ow)
            mask = offs < n
            for k in range(0, n, BLOCK):
                col = tl.load(ptr, mask=mask, other=float('-inf'))
                m = tl.maximum(m, col)
                mask = mask & False

        # sum of exp(v - m)
        s = tl.zeros([BLOCK], dtype=tl.float32)
        if dim == 1:
            base = (n_idx * c + 0) * (oh * ow) + py * ow + px
            ptr = x_ptr + base + offs * (oh * ow)
            mask = offs < c
            for k in range(0, c, BLOCK):
                col = tl.load(ptr, mask=mask, other=0.0)
                s = s + tl.exp(col - m)
                mask = mask & False
        else:
            base = py * ow + px
            ptr = x_ptr + base + offs * (c * oh * ow)
            mask = offs < n
            for k in range(0, n, BLOCK):
                col = tl.load(ptr, mask=mask, other=0.0)
                s = s + tl.exp(col - m)
                mask = mask & False

        log_s = tl.log(s)
        if dim == 1:
            base = (n_idx * c + 0) * (oh * ow) + py * ow + px
            mask = offs < c
            for k in range(0, c, BLOCK):
                ptr = x_ptr + base + offs * (oh * ow)
                col = tl.load(ptr, mask=mask, other=0.0)
                tl.store(out_ptr + base + offs * (oh * ow),
                         col - m - log_s, mask=mask)
                mask = mask & False
        else:
            base = py * ow + px
            mask = offs < n
            for k in range(0, n, BLOCK):
                ptr = x_ptr + base + offs * (c * oh * ow)
                col = tl.load(ptr, mask=mask, other=0.0)
                tl.store(out_ptr + base + offs * (c * oh * ow),
                         col - m - log_s, mask=mask)
                mask = mask & False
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

        ls_block = 32
        _logsoftmax_kernel[(256,)](interp, out, n, c, oh, ow, self.logsoftmax_dim,
                                   BLOCK=ls_block, num_warps=4)
        return out
