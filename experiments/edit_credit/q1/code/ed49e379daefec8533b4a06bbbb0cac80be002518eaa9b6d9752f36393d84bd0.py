import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bitwise_xor_kernel(A, B, OUT, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    offs = tl.arange(0, BLOCK)
    for base in range(pid * BLOCK, total, npg * BLOCK):
        idx = base + offs
        mask = idx < total
        a = tl.load(A + idx, mask=mask)
        b = tl.load(B + idx, mask=mask)
        out = (a.to(tl.int32) ^ b.to(tl.int32)).to(tl.float32)
        tl.store(OUT + idx, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        y = self.batch_norm(x)
        other = self.other
        out = torch.empty_like(y)
        total = y.numel()
        BLOCK = 1024
        _bitwise_xor_kernel[(256,)](y, other, out, total, BLOCK=BLOCK)
        return out
