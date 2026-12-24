import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_fused_kernel(x_ptr, out_ptr, L, half):
    # x: (N, L) contiguous float32. out = avg_pool1d(mish(x), kernel_size=2, stride=2).
    # out: (N, L//2). out[n, j] = (mish(x[n,2j]) + mish(x[n,2j+1])) / 2, mish(t)=t*sigmoid(t).
    # 2-D grid (N, L//2); one output element per program; flat contiguous offset.
    n = tl.program_id(0)
    j = tl.program_id(1)
    p = n * L + 2 * j
    a = tl.load(x_ptr + p)
    b = tl.load(x_ptr + p + 1)
    ma = a * tl.sigmoid(a)
    mb = b * tl.sigmoid(b)
    tl.store(out_ptr + n * half + j, (ma + mb) * 0.5)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N, L = x.shape
        half = L // 2
        out = torch.empty((N, half), dtype=x.dtype, device=x.device)
        _mish_avgpool1d_fused_kernel[(N, half)](x, out, L, half)
        return out
