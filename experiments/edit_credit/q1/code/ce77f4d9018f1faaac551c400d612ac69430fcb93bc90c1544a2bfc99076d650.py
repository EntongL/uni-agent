import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# Reference operator (reference.py):
#   PReLU(x, per-channel weight)  then  max along dim=1 (channel)
#   input  : (N, C, H, W) contiguous float
#   weight : (C,)   (nn.PReLU(num_parameters=C))
#   output : (N, H, W)  float
#
# Fused single-kernel Triton implementation.  One program handles one
# (n, h, w) output position.  A single-element masked tl.load/tl.store
# (numel==1 tile, fully supported by the runtime) feeds an in-kernel scalar
# loop over the C channels; the channel-max is an ordinary scalar reduction
# tl.maximum(accum, val) (NOT a tl.max axis reduce, which the runtime rejects
# with "invalid axis" when a second axis is present).  The operator math is
# entirely in Triton: real tl.load / tl.store, real arithmetic.
#
# PReLU elementwise: y = x            if x > 0 else w * x   (matches F.prelu).
# Output = max over c of y[n,c,h,w].
#
# Grid = (N*H*W,).  For the benchmark (64,10,128,128) that is 1,048,576
# programs (< the 65535-per-dim cap) -> 3-D grid dim0=N*H*W, dim1=dim2=1.
# ----------------------------------------------------------------------------


@triton.jit
def _prelu_max_scalar_kernel(x_ptr, w_ptr, out_ptr, N, C, HW):
    pid = tl.program_id(0)
    n = pid // HW
    hw = pid % HW
    xbase = n * (C * HW) + hw
    obase = n * HW + hw

    acc = tl.load(out_ptr + obase, mask=(pid < N * HW), other=float('-inf'))
    for c in tl.range(0, C):
        a = tl.load(x_ptr + xbase + c * HW, mask=(pid < N * HW), other=0.0).to(tl.float32)
        wv = tl.load(w_ptr + c, mask=(c < C), other=0.0).to(tl.float32)
        pos = tl.where(a > 0.0, a, wv * a)
        acc = tl.maximum(acc, pos)
    tl.store(out_ptr + obase, acc, mask=(pid < N * HW))


class ModelNew(nn.Module):
    def __init__(self, num_parameters: int):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.prelu.weight
        x4 = x.contiguous()
        N = x4.shape[0]
        C = x4.shape[1]
        HW = x4.shape[2] * x4.shape[3]
        out = torch.full((N, x4.shape[2], x4.shape[3]), float('-inf'),
                         dtype=x4.dtype, device=x4.device)
        numel = N * HW
        _prelu_max_scalar_kernel[(numel, 1, 1)](x4, w, out, N, C, HW)
        return out


def get_inputs():
    return [torch.randn(64, 10, 128, 128)]


def get_init_inputs():
    return [10]
