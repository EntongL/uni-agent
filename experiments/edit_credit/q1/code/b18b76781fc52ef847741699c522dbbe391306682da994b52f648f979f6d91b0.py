import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(x_ptr, other_ptr, out_ptr, HW, NCHUNK: tl.constexpr, NP: tl.constexpr):
    pid = tl.program_id(0)
    npp = NCHUNK // NP
    for it in tl.range(NCHUNK):
        i = pid * npp + it
        o = tl.load(other_ptr + (i % HW))
        xi = tl.load(x_ptr + i * HW)
        xi = tl.load(x_ptr + i * HW + HW) * xi
        xi = tl.load(x_ptr + i * HW + 2 * HW) * xi
        xi = xi.to(tl.int64)
        o = o.to(tl.int64)
        r = (xi ^ o).to(tl.float32)
        tl.store(out_ptr + i * HW, r)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))
        self.H = input_shape[2]
        self.W = input_shape[3]

    def forward(self, x):
        C = x.shape[1]
        H = self.H
        W = self.W
        N = x.shape[0] * H * W
        out = torch.empty((N, 1, H, W), device=x.device, dtype=torch.float32)
        NP = 256
        NCHUNK = N
        _prod_xor_kernel[(NP,)](x, self.other, out, H * W, NCHUNK=NCHUNK, NP=NP)
        return out
