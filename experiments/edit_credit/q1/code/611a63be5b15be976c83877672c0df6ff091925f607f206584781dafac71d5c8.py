import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sigmoid_kernel(x_ptr, y_ptr, out_ptr,
                             NX, NY,
                             BM: tl.constexpr, BN: tl.constexpr):
    # out has shape (NX, NY) i.e. (32, 64).
    # out[j, i] = sigmoid(x[i] + y[j])  ->  flat = j*NY + i
    pid_j = tl.program_id(0)   # j in [0, NX)  -> x index
    pid_i = tl.program_id(1)   # i in [0, NY)  -> y index
    j = pid_j * BM + tl.arange(0, BM)
    i = pid_i * BN + tl.arange(0, BN)
    mj = j < NX
    mi = i < NY
    m = mj[:, None] & mi[None, :]
    xv = tl.load(x_ptr + j, mask=mj, other=0.0)
    yv = tl.load(y_ptr + i, mask=mi, other=0.0)
    comb = xv[:, None] + yv[None, :]
    r = tl.sigmoid(comb)
    r = tl.where(m, r, 0.0)
    tl.store(out_ptr + j[:, None] * NY + i[None, :], r, mask=m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        NX = x.shape[0]
        NY = y.shape[0]
        out = torch.empty((NX, NY), device=x.device, dtype=x.dtype)
        BM, BN = 16, 16
        _meshgrid_sigmoid_kernel[(triton.cdiv(NX, BM), triton.cdiv(NY, BN))](
            x, y, out, NX, NY, BM=BM, BN=BN)
        return out
