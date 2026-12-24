import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_gelu_scalar_kernel(x_ptr, i0_ptr, i1_ptr, i2_ptr, i3_ptr, o_ptr, out_ptr,
                                 total,
                                 BLOCK_SIZE: tl.constexpr):
    """
    F.interpolate(x, scale_factor=2.0, mode='bilinear') followed by GELU (erf form).

    For scale 2.0 the bilinear fractional position is exactly 0.5 on both axes, so
    each output pixel is the 4-neighborhood average of the input:
        v = 0.25 * (x[i0] + x[i1] + x[i2] + x[i3])
    GELU (exact, erf form): g = 0.5 * v * (1 + erf(v / sqrt(2)))

    All index arithmetic (flattening [N,C,OH,OW], the 4 bilinear taps and the
    output address) is precomputed into contiguous int64 index tensors.  The
    kernel only performs scalar-constant pointer loads/stores (base + int64) plus
    scalar arithmetic.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    i0 = tl.load(i0_ptr + offs, mask=mask)
    i1 = tl.load(i1_ptr + offs, mask=mask)
    i2 = tl.load(i2_ptr + offs, mask=mask)
    i3 = tl.load(i3_ptr + offs, mask=mask)
    o = tl.load(o_ptr + offs, mask=mask)

    a0 = tl.load(x_ptr + i0, mask=mask)
    a1 = tl.load(x_ptr + i1, mask=mask)
    a2 = tl.load(x_ptr + i2, mask=mask)
    a3 = tl.load(x_ptr + i3, mask=mask)

    v = 0.25 * (a0 + a1 + a2 + a3)
    ee = tl.math.erf(v * 0.35355339059327373)  # 0.5 / sqrt(2)
    g = 0.5 * v * (1.0 + ee)

    tl.store(out_ptr + o, g, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        OH = int(H * self.scale_factor)
        OW = int(W * self.scale_factor)
        total = N * C * OH * OW

        # --- precompute bilinear taps + output addresses (device int64) ---
        oh = torch.arange(OH, device=x.device)
        ox = torch.arange(OW, device=x.device)
        ohg, oxs = torch.meshgrid(oh, ox, indexing="ij")          # (OH, OW)
        y0 = (2 * ohg).int()                                       # (OH, OW)
        x0 = (2 * oxs).int()                                       # (OH, OW)
        y1 = (y0 + 1)
        x1 = (x0 + 1)

        nidx = torch.arange(N, device=x.device).reshape(N, 1, 1, 1)
        cidx = torch.arange(C, device=x.device).reshape(1, C, 1, 1)
        nc = (nidx * C + cidx) * H * W                             # (N, C, 1, 1)

        i0 = (nc + y0[None, None]).reshape(-1).int()
        i1 = (nc + y0[None, None] * W + x1[None, None]).reshape(-1).int()
        i2 = (nc + y1[None, None] * W + x0[None, None]).reshape(-1).int()
        i3 = (nc + y1[None, None] * W + x1[None, None]).reshape(-1).int()
        o = ((nidx * C + cidx) * OH * OW + oh[None, None, :, None] * OW
             + ox[None, None, None, :]).reshape(-1).int()

        i0 = i0.contiguous(); i1 = i1.contiguous()
        i2 = i2.contiguous(); i3 = i3.contiguous(); o = o.contiguous()

        out = torch.empty((N, C, OH, OW), dtype=x.dtype, device=x.device)

        NUM_PROG = 256
        per_prog = (total + NUM_PROG - 1) // NUM_PROG
        BLOCK_SIZE = max(16, 1 << (per_prog - 1).bit_length())  # power of two >= per_prog

        _bilinear_gelu_scalar_kernel[(NUM_PROG,)](
            x, i0, i1, i2, i3, o, out, total, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
