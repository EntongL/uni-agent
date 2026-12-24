import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(Xp, Op, Cp,
                     C, S,  # C channels, S spatial
                     BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    xrow = Xp + row * (C * S)
    orow = Op

    prod_val = tl.full((), 1.0, tl.float32)
    for c in tl.static_range(C):
        base = xrow + c * S
        # exact per-channel product: sum(log1p(v)) then exp
        ssum = tl.zeros((BLOCK_SIZE,), tl.float32)
        for s in range(0, S, BLOCK_SIZE):
            offs = s + tl.arange(0, BLOCK_SIZE)
            v = tl.load(base + offs)
            ssum += tl.log1p(v)
        logprod = tl.sum(ssum, 0)
        prod_val = prod_val * tl.exp(logprod)

    obits = tl.load(orow)
    out = tl.bitwise_xor(prod_val, obits)

    Cp += row
    tl.store(Cp, out)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))
        self.input_shape = input_shape
        self.other_shape = other_shape

    def forward(self, x):
        B, C, H, W = x.shape
        S = H * W
        x2 = x.reshape(B, C, S).contiguous()
        other = self.other.reshape(S).contiguous()
        out = torch.empty((B, 1, H, W), dtype=torch.float32, device=x.device)
        out2 = out.reshape(B, H * W).contiguous()
        _prod_xor_kernel[(B,)](x2, other, out2, C, S, BLOCK_SIZE=1024)
        return out
