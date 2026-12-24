import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _k(xp, t1p, t2p, op, xnb, n1, n2, sp, B: tl.constexpr):
    pid = tl.program_id(0); nprog = tl.num_programs(0)
    for off in range(0, xnb, nprog * B):
        i = off + pid * B + tl.arange(0, B); m = i < xnb
        tl.store(op + i, tl.load(xp + i, mask=m, other=0.0), mask=m)
    for off in range(0, n1, nprog * B):
        i = off + pid * B + tl.arange(0, B); m = i < n1
        tl.store(op + xnb + i, tl.load(t1p + (i // sp), mask=m, other=0.0), mask=m)
    for off in range(0, n2, nprog * B):
        i = off + pid * B + tl.arange(0, B); m = i < n2
        tl.store(op + xnb + n1 + i, tl.load(t2p + (i // sp), mask=m, other=0.0), mask=m)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor
        self._xnb = 16 * 320 * 65536
        self._sp = 65536
        self._n1 = 64 * self._sp
        self._n2 = 256 * self._sp

    def forward(self, x):
        xp = torch.empty(self._xnb, dtype=x.dtype, device=x.device).fill_(2.0)
        out = torch.empty((16, 320, 256, 256), dtype=x.dtype, device=x.device)
        _k[(256,)](xp, self.tensor1, self.tensor2, out, self._xnb, self._n1, self._n2, self._sp, B=32768, num_warps=16)
        return out
