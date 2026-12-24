import torch
import triton
import triton.language as tl


@triton.jit
def _sga_sort_add_k(xp, ap, op, B, C, BI, BK, BJ, NS):
    m = tl.program_id(0)
    ib = tl.arange(0, BI)
    kb = tl.arange(0, BK)
    jb = tl.arange(0, BJ)
    r0 = m * C
    x0 = tl.load(xp + r0 + ib[:, None, None] * C + kb[None, :, None] * BJ + jb[None, None, :])
    for _s in tl.static_range(NS):
        if _s % 2 == 0:
            i2 = ib + 1
            i2m = (i2 < BI) & (i2[None, :, :] < B)
            i2 = tl.where(i2m, i2, ib)
            x2 = tl.load(xp + r0 + i2[:, None, None] * C + kb[None, :, None] * BJ + jb[None, None, :])
            sv = x2 > x0
        else:
            j2 = jb + 1
            j2m = (j2 < BJ) & (kb[None, :, None] * BJ + j2[None, None, :] < C)
            j2 = tl.where(j2m, j2, jb)
            x2 = tl.load(xp + r0 + ib[:, None, None] * C + kb[None, :, None] * BJ + j2[None, None, :])
            sv = x2 > x0
        m1 = tl.minimum(x0, x2)
        m2 = tl.maximum(x0, x2)
        x0 = tl.where(sv, m1, x0)
        x2 = tl.where(sv, m2, x2)
    a = tl.load(ap)
    tl.store(op + r0 + ib[:, None, None] * C + kb[None, :, None] * BJ + jb[None, None, :], x0 + a)


class ModelNew(torch.nn.Module):
    def __init__(self, vector_size, addend):
        super().__init__()
        self.vector_size = int(vector_size)
        self.addend = torch.nn.Parameter(torch.tensor(addend))

    def forward(self, x):
        xd = x.device
        addend_dev = self.addend.to(device=xd)

        def _flat_row(x2f):
            n2 = int(x2f.shape[0])
            C = self.vector_size
            o2f = torch.empty_like(x2f)
            BI = triton.next_power_of_2(n2)
            BK = 1
            BJ = triton.next_power_of_2(C)
            NS = 2 * max(1, (BI - 1) + (BJ - 1))
            _sga_sort_add_k[(n2, 1, 1)](x2f, addend_dev, o2f, n2, C, BI, BK, BJ, NS)
            return o2f.reshape(x.shape)

        if x.dim() == 2:
            return _flat_row(x)
        if x.dim() == 1:
            x2f = x.reshape(-1, self.vector_size)
            return _flat_row(x2f)
        x2f = x.reshape(-1, self.vector_size)
        return _flat_row(x2f)
