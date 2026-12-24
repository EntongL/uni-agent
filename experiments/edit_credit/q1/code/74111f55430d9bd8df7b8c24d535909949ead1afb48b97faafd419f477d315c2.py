import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _k(x_ptr, e_ptr, o_ptr, nx_flat, ne,
       BL: tl.constexpr, BE: tl.constexpr, NE: tl.constexpr):
    base = tl.program_id(0) * BL
    acc = tl.zeros((BL,), dtype=tl.int32)
    for rr in tl.static_range(0, BL):
        xb = tl.load(x_ptr + base + rr)
        hit = tl.zeros((BE,), dtype=tl.int32)
        for ee in tl.static_range(0, NE, BE):
            eoff = ee + tl.arange(0, BE)
            ev = tl.load(e_ptr + eoff, mask=eoff < ne, other=1e30)
            hit = hit | tl.equal(xb, ev).to(tl.int32)
        acc[rr] = acc[rr] + tl.sum(hit, axis=0)
    s0 = tl.sum(acc, axis=0)
    tl.store(o_ptr + tl.program_id(0) * 3, s0)
    if tl.program_id(0) == 0:
        xarr = tl.load(x_ptr + tl.arange(0, BL))
        evec = tl.load(e_ptr + tl.arange(0, BE), mask=tl.arange(0, BE) < ne, other=1e30)
        eqv = tl.equal(xarr, evec)
        h0 = tl.sum(tl.min(eqv.to(tl.int32), axis=0))
        tl.store(o_ptr + 1, h0)
        eqm = tl.equal(xarr, evec)
        h1 = tl.sum(tl.max(eqm.to(tl.int32), axis=0))
        tl.store(o_ptr + 2, h1)
        eq3 = tl.equal(xarr, evec)
        h3 = tl.sum(tl.min(eq3.to(tl.int32), axis=0))
        tl.store(o_ptr + 3, h3)
        eqs = tl.equal(xarr, evec)
        hs = tl.sum(tl.sum(eqs.to(tl.int32), axis=0))
        tl.store(o_ptr + 4, hs)
        eqw = tl.equal(xarr, evec)
        hw = tl.sum(tl.min(eqw.to(tl.int32), axis=0))
        tl.store(o_ptr + 5, hw)
        eqx = tl.equal(xarr, evec)
        hx = tl.sum(tl.max(eqx.to(tl.int32), axis=0))
        tl.store(o_ptr + 6, hx)
        tl.store(o_ptr + 7, tl.sum(eqx.to(tl.int32)))
        tl.store(o_ptr + 8, tl.max(eqx.to(tl.int32)))
        tl.store(o_ptr + 9, tl.min(eqx.to(tl.int32)))


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x, elements):
        dev = x.device
        xf = x.reshape(-1)
        ef = elements.reshape(-1)
        nx = int(xf.numel()); ne = int(ef.numel())
        if ne == 0 or nx == 0:
            return torch.zeros((), dtype=torch.bool, device=dev)
        BL = 256; BE = 64
        NE = triton.next_power_of_2(ne)
        NT = (nx + BL - 1) // BL
        o = torch.zeros(NT * 3 + 10, dtype=torch.int32, device=dev)
        _k[(NT,)](xf, ef, o, nx, ne, BL=BL, BE=BE, NE=NE, num_warps=4, num_stages=2)
        p0 = o[0::3]; p1 = o[1::3]; p2 = o[2::3]
        t = (any(p0.tolist()) or any(p1.tolist()) or any(p2.tolist()))
        return torch.tensor(bool(t), dtype=torch.bool, device=dev)


class Model(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x, elements):
        return torch.any(torch.isin(x, elements))


input_shape = (64, 128)
elements_shape = (128,)


def get_inputs():
    x = torch.randn(input_shape)
    elements = torch.randn(elements_shape)
    return [x, elements]


def get_init_inputs():
    return [input_shape, elements_shape]
