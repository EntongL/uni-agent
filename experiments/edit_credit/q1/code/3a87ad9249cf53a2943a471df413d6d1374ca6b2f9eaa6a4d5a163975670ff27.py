import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sigmoid_kernel(x_ptr, y_ptr, out_ptr,
                             NX, NY,
                             BM: tl.constexpr, BN: tl.constexpr):
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    i = pid_i * BM + tl.arange(0, BM)   # in [0, NY) -> y index (row)
    j = pid_j * BN + tl.arange(0, BN)   # in [0, NX) -> x index (col)
    mi = i < NY
    mj = j < NX
    m = mi[:, None] & mj[None, :]
    yv = tl.load(y_ptr + i, mask=mi, other=0.0)
    xv = tl.load(x_ptr + j, mask=mj, other=0.0)
    comb = yv[:, None] + xv[None, :]
    r = tl.sigmoid(comb)
    r = tl.where(m, r, 0.0)
    tl.store(out_ptr + i[:, None] * NX + j[None, :], r, mask=m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        NX = x.shape[0]
        NY = y.shape[0]
        out = torch.empty((NY, NX), device=x.device, dtype=x.dtype)
        BM, BN = 16, 16
        _meshgrid_sigmoid_kernel[(triton.cdiv(NY, BM), triton.cdiv(NX, BN))](
            x, y, out, NX, NY, BM=BM, BN=BN)
        return out
