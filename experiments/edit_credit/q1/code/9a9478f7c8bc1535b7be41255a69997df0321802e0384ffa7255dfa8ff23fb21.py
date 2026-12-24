import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(
    x_ptr, out_ptr,
    L,
    BLOCK: tl.constexpr,
):
    # x: (N, L) float32. y = mish(x); out = avg_pool1d(y, kernel_size=2, stride=2).
    # Output shape (N, L // 2). Each output element is the mean of a contiguous
    # pair of mish values: out[n, j] = (mish(x[n, 2j]) + mish(x[n, 2j+1])) / 2.
    n = tl.program_id(0)
    j = tl.program_id(1)

    base = x_ptr + n * L
    v0 = tl.load(base + 2 * j)
    v1 = tl.load(base + 2 * j + 1)

    s0 = tl.sigmoid(v0)
    m0 = v0 * s0
    s1 = tl.sigmoid(v1)
    m1 = v1 * s1

    out = (m0 + m1) * 0.5
    tl.store(out_ptr + n * (L // 2) + j, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N, L = x.shape
        out = torch.empty((N, L // 2), dtype=x.dtype, device=x.device)
        _mish_avgpool1d_kernel[(N, L // 2)](x, out, L, BLOCK=1)
        return out
