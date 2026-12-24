import torch
import triton
import triton.language as tl


@triton.jit
def _blocksum_kernel(inp1, inp2, P1, P2, R,
                     so, BL: tl.constexpr):
    # one program per (row, block): writes the block total sum
    r = tl.program_id(0)
    j = tl.program_id(1)
    base = r * so
    offs = j * BL + tl.arange(0, BL)
    tl.store(P1 + r * R + j, tl.sum(tl.load(inp1 + base + offs, mask=offs < BL, other=0.0)))
    tl.store(P2 + r * R + j, tl.sum(tl.load(inp2 + base + offs, mask=offs < BL, other=0.0)))


@triton.jit
def _main_kernel(inp1, inp2, out, P1, P2,
                 L1, L2, NB, R,
                 so, BL: tl.constexpr):
    # one program per row; BL covers the full (L1 + L2) concat axis
    r = tl.program_id(0)
    base = r * so
    offs = tl.arange(0, BL)
    m1 = offs < L1
    m2 = offs < L2

    x1 = tl.load(inp1 + base + offs, mask=m1, other=0.0)
    x2 = tl.load(inp2 + base + offs, mask=m2, other=0.0)

    # per-element running prefix of the TOTAL sum of each fully-covered block before offs
    c1 = tl.zeros((BL,), dtype=inp1.dtype.element_ty)
    c2 = tl.zeros((BL,), dtype=inp2.dtype.element_ty)
    for k in range(0, NB):
        kk = k * BL + tl.arange(0, BL)
        c1 += tl.load(P1 + r * R + kk, mask=kk < NB, other=0.0)
        c2 += tl.load(P2 + r * R + kk, mask=kk < NB, other=0.0)

    tl.store(out + base + offs, c1 + tl.cumsum(x1, 0), mask=m1)
    tl.store(out + base + L1 + offs, c2 + tl.cumsum(x2, 0), mask=m2)


class ModelNew(torch.nn.Module):
    def __init__(self, num_features, dim):
        super(ModelNew, self).__init__()
        self.dim = dim
        self.num_features = num_features

    def forward(self, input1, input2):
        shp1 = input1.shape
        shp2 = input2.shape
        d = self.dim
        nd1 = input1.dim()
        nd2 = input2.dim()

        L1 = shp1[d]
        L2 = shp2[d]

        # rows = product of all dims except the cumsum/concat dim
        R1 = 1
        R2 = 1
        for i in range(nd1):
            if i != d:
                R1 *= shp1[i]
        for i in range(nd2):
            if i != d:
                R2 *= shp2[i]

        R = max(R1, R2)
        so = R1 * R2  # full contiguous row stride

        inp1 = input1.contiguous()
        inp2 = input2.contiguous()

        out_shape = list(shp1)
        out_shape[d] = L1 + L2
        out = torch.empty(out_shape, dtype=input1.dtype, device=input1.device)

        # single-block form: BL covers the whole concat axis, no dynamic loop over the axis
        BL = triton.next_power_of_2(L1 + L2)
        NB = (L1 + BL - 1) // BL  # number of fully-covered cumsum blocks
        Rb = NB + 1                # padded partials length (safe for the last partial read)

        dev = input1.device
        P1 = torch.empty((R, Rb), dtype=input1.dtype, device=dev)
        P2 = torch.empty((R, Rb), dtype=input1.dtype, device=dev)

        _blocksum_kernel[(R, NB)](inp1, inp2, P1, P2, R, so, BL=BL)
        _main_kernel[(R,)](inp1, inp2, out, P1, P2, L1, L2, NB, R, so, BL=BL)
        return out
