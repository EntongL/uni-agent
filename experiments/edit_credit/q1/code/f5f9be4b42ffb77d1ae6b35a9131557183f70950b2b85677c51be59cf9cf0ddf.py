import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(
    x_ptr, out_ptr,
    L,
    half,
    JT: tl.constexpr,
):
    # x: (N, L) float32. y = mish(x); out = avg_pool1d(y, kernel_size=2, stride=2).
    # Output shape (N, L // 2). out[n, j] = (mish(x[n,2j]) + mish(x[n,2j+1])) / 2.
    # Grid is 1-D over rows (n); each program loops over its row's j in tiles of JT.
    n = tl.program_id(0)
    xrow = x_ptr + n * L
    orow = out_ptr + n * half

    j0 = 0
    while j0 < half:
        offs = j0 + tl.arange(0, JT)
        v0 = tl.load(xrow + 2 * offs)
        v1 = tl.load(xrow + 2 * offs + 1)
        m0 = v0 * tl.sigmoid(v0)
        m1 = v1 * tl.sigmoid(v1)
        res = (m0 + m1) * 0.5
        tl.store(orow + offs, res)
        j0 += JT


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N, L = x.shape
        half = L // 2
        out = torch.empty((N, half), dtype=x.dtype, device=x.device)
        JT = 64
        _mish_avgpool1d_kernel[(N,)](x, out, L, half, JT=JT)
        return out
