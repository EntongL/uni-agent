import torch
import torch.nn as nn
import triton
import triton.language as tl


# Diagnostics (raise on first failure so the JSON error carries the value):
#   K2a: c=(a.to(int32)).to(float32);  raise unless bit-identical to a
#   K3:  c=(tl.cdiv(a,1) ^ tl.cdiv(b,1)).to(float32); neq vs gt
#   K4:  c=(tl.floor(a).to(int32) ^ tl.floor(b).to(int32)).to(float32); neq


@triton.jit
def _k2a(A, C, N, TILE_N: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * TILE_N + tl.arange(0, TILE_N)
    mask = offs < N
    a = tl.load(A + offs, mask=mask, other=0.0)
    c = (a.to(tl.int32)).to(tl.float32)
    tl.store(C + offs, c, mask=mask)


@triton.jit
def _k3(A, B, C, N, TILE_N: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * TILE_N + tl.arange(0, TILE_N)
    mask = offs < N
    a = tl.load(A + offs, mask=mask, other=0.0)
    b = tl.load(B + offs, mask=mask, other=0.0)
    c = (tl.cdiv(a, 1) ^ tl.cdiv(b, 1)).to(tl.float32)
    tl.store(C + offs, c, mask=mask)


@triton.jit
def _k4(A, B, C, N, TILE_N: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * TILE_N + tl.arange(0, TILE_N)
    mask = offs < N
    a = tl.load(A + offs, mask=mask, other=0.0)
    b = tl.load(B + offs, mask=mask, other=0.0)
    c = (tl.floor(a).to(tl.int32) ^ tl.floor(b).to(tl.int32)).to(tl.float32)
    tl.store(C + offs, c, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        dev = x.device
        N = 4096
        a = torch.randn(N, device=dev, dtype=torch.float32)
        b = torch.randn(N, device=dev, dtype=torch.float32)
        gt = (a.view(torch.int32) ^ b.view(torch.int32)).view(torch.float32)

        c = torch.empty(N, device=dev, dtype=torch.float32)
        _k2a[(N // 1024,)](a, c, N, TILE_N=1024)
        neq = int((~c.eq(a)).sum().item())
        raise RuntimeError("K2a_cast_noop neq=%d" % neq)
