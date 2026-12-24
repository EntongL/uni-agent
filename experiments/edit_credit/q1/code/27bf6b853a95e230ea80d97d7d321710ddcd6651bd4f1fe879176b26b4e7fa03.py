import torch
import triton
import triton.language as tl


@triton.jit
def _sga_k(xp, ap, op, C, BI, BK, BJ, NS):
    m = tl.program_id(0)
    ib = tl.arange(0, BI)
    kb = tl.arange(0, BK)
    jb = tl.arange(0, BJ)
    x0 = tl.load(xp + m * C + ib[:, None, None] * C + kb[None, :, None] * BJ + jb[None, None, :])
    for _s in tl.static_range(NS):
        if _s % 2 == 0:
            i2 = ib + 1
            i2m = (i2 < BI) & (i2[None, :, :] < C)
            i2 = tl.where(i2m, i2, ib)
            x2 = tl.load(xp + m * C + i2[:, None, None] * C + kb[None, :, None] * BJ + jb[None, None, :])
            sv = x2 > x0
        else:
            j2 = jb + 1
            j2m = (j2 < BJ) & (kb[None, :, None] * BJ + j2[None, None, :] < C)
            j2 = tl.where(j2m, j2, jb)
            x2 = tl.load(xp + m * C + ib[:, None, None] * C + kb[None, :, None] * BJ + j2[None, None, :])
            sv = x2 > x0
        x0 = tl.where(sv, x2, x0)
        x2 = tl.where(sv, x0, x2)
    a = tl.load(ap)
    tl.store(op + m * C + ib[:, None, None] * C + kb[None, :, None] * BJ + jb[None, None, :], x0 + a)


class ModelNew(torch.nn.Module):
    def __init__(self, vector_size, addend):
        super().__init__()
        self.vector_size = int(vector_size)
        self.addend = torch.nn.Parameter(torch.tensor(addend))

    def forward(self, x):
        xd = x.device
        addend_dev = self.addend.to(device=xd)
        x2 = x.reshape(-1, self.vector_size)
        n2 = int(x2.shape[0])
        C = self.vector_size
        out2 = torch.empty_like(x2)
        BI = triton.next_power_of_2(C)
        BK = 1
        BJ = 16
        NS = 2 * (BI - 1) + 2 * (BJ - 1)
        _sga_k[(n2, 1, 1)](x2, addend_dev, out2, C, BI, BK, BJ, NS)
        return out2.reshape(x.shape)
