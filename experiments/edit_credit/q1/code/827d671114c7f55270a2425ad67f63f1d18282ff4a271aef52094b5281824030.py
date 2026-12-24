import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _dbg_kernel(D, DIV, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    o = pid * BLOCK + tl.arange(0, BLOCK)
    m = o < N
    d = tl.load(D + o, mask=m, other=0.0)
    tl.store(DIV + o, d, mask=m)


@triton.jit
def _rhe(x):
    pos = tl.math.floor(x + 0.5)
    neg = tl.math.ceil(x - 0.5)
    return tl.where(x >= 0, pos, neg)


@triton.jit
def _probe_kernel(X, Y, DBG, x_h, x_w, o_h, o_w, pad_left, pad_top, pad_bottom,
                  divisor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    o = pid * BLOCK + tl.arange(0, BLOCK)
    o_mask = o < o_h * o_w
    ow = o % o_w
    oh = (o // o_w) % o_h
    nc = o // (o_h * o_w)
    sh = oh - pad_top
    sw = ow - pad_left
    inside = (sh >= 0) & (sh < x_h) & (sw >= 0) & (sw < x_w)
    src_linear = nc * x_h * x_w + sh * x_w + sw
    src_linear = tl.where(inside, src_linear, 0)
    x = tl.load(X + src_linear, mask=o_mask & inside, other=0.0)

    # probe values
    v0 = _rhe(x) * (1.0 / divisor) * divisor
    v1 = _rhe(x / divisor) * divisor
    v2 = _rhe(x) * divisor
    v3 = x * (1.0 / divisor)

    # write the probe value v1 at the front, and scatter a few scalars
    sel = o < 4
    tl.store(Y + o, tl.where(sel, v1, v0), mask=o_mask)
    # store divisor and x samples into DBG: [0]=divisor,[1]=x[0],[2]=v1[0],[3]=v2[0],[4]=v3[0],[5]=x[0]/divisor
    first = (o == 0)
    tl.store(DBG + 0, divisor, mask=first)
    tl.store(DBG + 1, x, mask=first)
    tl.store(DBG + 2, v1, mask=first)
    tl.store(DBG + 3, v2, mask=first)
    tl.store(DBG + 4, v3, mask=first)
    tl.store(DBG + 5, x / divisor, mask=first)


class ModelNew(nn.Module):
    def __init__(self, pad_width, rounding_divisor):
        super().__init__()
        self.pad_width = tuple(pad_width)
        self.rounding_divisor = rounding_divisor

    def forward(self, x):
        n, c, x_h, x_w = x.shape
        pad_left, pad_right, pad_top, pad_bottom = self.pad_width
        o_h = x_h + pad_top + pad_bottom
        o_w = x_w + pad_left + pad_right
        out = torch.empty((n, c, o_h, o_w), device=x.device, dtype=x.dtype)

        div = float(self.rounding_divisor)
        print("PROBE divisor=", repr(div), type(div), flush=True)

        DBG = torch.zeros(8, device=x.device, dtype=x.dtype)
        _probe_kernel[(1,)](
            x, out, DBG, x_h, x_w, o_h, o_w,
            pad_left, pad_top, pad_bottom, div, BLOCK=1024,
        )
        print("PROBE DBG=", DBG.tolist(), flush=True)
        print("PROBE out[0:4]=", out.flatten()[:4].tolist(), flush=True)

        # full compute (v0 formula) for the returned tensor
        total = out.numel()
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _probe_kernel[grid](
            x, out, DBG, x_h, x_w, o_h, o_w,
            pad_left, pad_top, pad_bottom, div, BLOCK=BLOCK,
        )
        return out
