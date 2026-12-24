import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(
    x_ptr, out_ptr,
    L,
    N,
    JT: tl.constexpr,
):
    # x: (N, L) contiguous float32. y = mish(x); out = avg_pool1d(y, k=2, s=2).
    # out: (N, L//2); out[n, j] = (mish(x[n,2j]) + mish(x[n,2j+1])) / 2.
    # Grid 1-D over rows (n); each program tiles its row's j. Flat integer offsets.
    n = tl.program_id(0)
    half = L // 2

    j0 = 0
    while j0 < half:
        offs = j0 + tl.arange(0, JT)

        v0_off = n * L + 2 * offs
        v1_off = n * L + 2 * offs + 1
        v0 = tl.load(x_ptr + v0_off)
        v1 = tl.load(x_ptr + v1_off)

        m0 = v0 * tl.sigmoid(v0)
        m1 = v1 * tl.sigmoid(v1)
        res = (m0 + m1) * 0.5

        o_off = n * half + offs
        tl.store(out_ptr + o_off, res)
        j0 += JT


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N, L = x.shape
        half = L // 2
        out = torch.empty((N, half), dtype=x.dtype, device=x.device)
        JT = 64
        _mish_avgpool1d_kernel[(N,)](x, out, L, N, JT=JT)
        return out
