import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused SiLU + expm1 in fp32, matching the reference exactly:
#   expm1(silu(z)) = expm1( z * sigmoid(z) )
# A single fused Triton kernel over the Linear output (pure elementwise; the
# linear projection itself uses the shared fp32 nn.Linear weights).
@triton.jit
def _fused_silu_expm1(Zp, Op, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    z = tl.load(Zp + offs, mask=mask).to(tl.float32)
    e = tl.exp(-z)
    sigmoid = 1.0 / (1.0 + e)
    silu = z * sigmoid
    y = tl.exp(silu) - 1.0
    tl.store(Op + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.silu = nn.SiLU()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x2 = x.contiguous().to(torch.float32)
        z = self.linear(x2)
        n_elem = z.numel()
        y = torch.empty_like(z)
        BLOCK_SIZE = 256
        _fused_silu_expm1[(triton.cdiv(n_elem, BLOCK_SIZE),)](z, y, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return y
