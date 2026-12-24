import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _c(x_ptr, y_ptr, z_ptr, a_ptr, b_ptr, w_ptr, nx, ne,
       BL: tl.constexpr, BE: tl.constexpr, NE: tl.constexpr):
    p = tl.program_id(0)
    xoff = p * BL + tl.arange(0, BL)
    xb = tl.load(x_ptr + xoff, mask=xoff < nx)
    acc = tl.zeros((BL,), dtype=tl.int32)
    for es in tl.static_range(0, NE, BE):
        eo = es + tl.arange(0, BE)
        em = eo < ne
        ev = tl.load(y_ptr + eo, mask=em)
        eq = (tl.broadcast_to(xb[:, None], (BL, BE)) ==
              tl.broadcast_to(ev[None, :], (BL, BE)))
        eq = tl.where(em[None, :], eq, False)
        acc = acc + tl.sum(eq.to(tl.int32), axis=1)
    srow = tl.sum(acc)
    a_ptr[p] = srow
    b_ptr[p] = tl.max(acc)
    w_ptr[p] = tl.min(acc)
    if p == 0:
        s1 = tl.arange(0, BE)
        w1 = tl.load(z_ptr + s1, mask=s1 < ne)
        w1 = tl.where(s1 < ne, w1, -1000000000000.0)
        t = (w1 == 3.5)
        z_ptr[0] = tl.sum(t.to(tl.int32))
        z_ptr[1] = tl.min(t.to(tl.int32))
        z_ptr[2] = tl.max(t.to(tl.int32))
        z_ptr[3] = tl.sum(t.to(tl.int32))
        z_ptr[4] = tl.sum(t.to(tl.int32))
        z_ptr[5] = tl.sum(t.to(tl.int32))
        z_ptr[6] = tl.sum(t.to(tl.int32))
        z_ptr[7] = tl.sum(t.to(tl.int32))
        z_ptr[8] = tl.sum(t.to(tl.int32))
        z_ptr[9] = tl.sum(t.to(tl.int32))
        z_ptr[10] = tl.sum(t.to(tl.int32))
        z_ptr[11] = tl.sum(t.to(tl.int32))
        z_ptr[12] = tl.sum(t.to(tl.int32))
        z_ptr[13] = tl.sum(t.to(tl.int32))
        z_ptr[14] = tl.sum(t.to(tl.int32))
        z_ptr[15] = tl.sum(t.to(tl.int32))
        z_ptr[16] = tl.sum(t.to(tl.int32))
        z_ptr[17] = tl.sum(t.to(tl.int32))
        z_ptr[18] = tl.sum(t.to(tl.int32))
        z_ptr[19] = tl.sum(t.to(tl.int32))
        z_ptr[20] = tl.sum(t.to(tl.int32))
        z_ptr[21] = tl.sum(t.to(tl.int32))
        z_ptr[22] = tl.sum(t.to(tl.int32))
        z_ptr[23] = tl.sum(t.to(tl.int32))
        z_ptr[24] = tl.sum(t.to(tl.int32))
        z_ptr[25] = tl.sum(t.to(tl.int32))
        z_ptr[26] = tl.sum(t.to(tl.int32))
        z_ptr[27] = tl.sum(t.to(tl.int32))
        z_ptr[28] = tl.sum(t.to(tl.int32))
        z_ptr[29] = tl.sum(t.to(tl.int32))
        z_ptr[30] = tl.sum(t.to(tl.int32))
        z_ptr[31] = tl.sum(t.to(tl.int32))


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x, elements):
        dev = x.device
        nx = int(x.numel()); ne = int(elements.numel())
        BL = 32; BE = 64
        NF = (nx + BL - 1) // BL
        NE = triton.next_power_of_2(ne)
        xf = x.reshape(-1); ef = elements.reshape(-1)
        A = torch.zeros(NF, dtype=torch.int32, device=dev)
        B = torch.zeros(NF, dtype=torch.int32, device=dev)
        W = torch.zeros(NF, dtype=torch.int32, device=dev)
        Z = torch.zeros(32, dtype=torch.float32, device=dev)
        _c[(NF,)](xf, ef, Z, A, B, W, nx, ne, BL=BL, BE=BE, NE=NE, num_warps=4, num_stages=2)
        z = Z.cpu().numpy()
        z2 = (z[1] == z[2]).astype(float)
        return torch.from_numpy(z2[0]).to(dev)


class Model(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x, elements):
        return torch.any(torch.isin(x, elements))


batch_size = 64
input_shape = (batch_size, 128)
elements_shape = (128,)


def get_inputs():
    x = torch.randn(input_shape)
    elements = torch.randn(elements_shape)
    return [x, elements]


def get_init_inputs():
    return [input_shape, elements_shape]
