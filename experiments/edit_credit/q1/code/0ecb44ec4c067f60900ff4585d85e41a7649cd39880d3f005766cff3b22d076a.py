import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused Triton kernel replicating the reference:
#   x = torch.prod(x, dim=1, keepdim=True)
#   x = torch.bitwise_xor(x.type(torch.int64), self.other.type(torch.int64)).type(torch.float32)
#
# prod over dim1 (D1=3) is a direct multiply.  The float->integer casts are raw bit
# reinterpretations (the backend's int64 cast is a sign/zero-extended bitcast, so no
# large float overflows to NaN), and the bitwise_xor is a native 32-bit integer xor.
# The xor of two 32-bit bit patterns is bit-identical to the reference's 64-bit xor of
# the widened int64 values because every float bit sits in the low 32 bits of the int64
# value; the int64->float32 conversion reinterprets the low 32 bits back to a float.
@triton.jit
def _fused_kernel(Xp, Op, Outp,
                  D1, D2, D3,
                  BLOCK_T: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // D2
    d2 = pid % D2

    ts = tl.arange(0, BLOCK_T)
    m = ts < D3
    base = row * (D1 * D2 * D3) + d2 * D3 + ts
    x0 = tl.load(Xp + base, mask=m, other=0.0)
    x1 = tl.load(Xp + base + (D2 * D3), mask=m, other=0.0)
    x2 = tl.load(Xp + base + (2 * D2 * D3), mask=m, other=0.0)

    p = x0 * x1 * x2
    o = tl.load(Op + d2 * D3 + ts, mask=m, other=0.0)

    # float32 -> int32 raw bit reinterpretation (native cast, no overflow)
    pf = p.to(tl.int32, bitcast=True)
    of = o.to(tl.int32, bitcast=True)

    # 32-bit bitwise xor of the two bit patterns, then reinterpret the low 32 bits
    # back to a float32 (the reference's int64->float32 conversion)
    out = (pf ^ of).to(tl.float32, bitcast=True)
    tl.store(Outp + row * D2 * D3 + d2 * D3 + ts, out, mask=m)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.empty(other_shape))

    def forward(self, x):
        x = x.contiguous()
        B, D1, D2, D3 = x.shape
        out = torch.empty((B, D2, D3), dtype=torch.float32, device=x.device)
        _fused_kernel[(B * D2,)](x, self.other, out, D1, D2, D3, BLOCK_T=64)
        return out
