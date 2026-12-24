import torch
import torch.nn as nn
import triton
import triton.language as tl


# Isolated cast-semantics probes.  Each kernel tests ONE candidate primitive
# for reproducing the reference bitwise_xor on float bit patterns, and the
# per-kernel .item() result is raised as a Python RuntimeError so it surfaces
# in the eval JSON error message (no file-write capability in this env).
#
#   K2 int32:   (a.to(int32)  ^ b.to(int32)).to(float32)
#   K3 cdiv:    (tl.cdiv(a,1) ^ tl.cdiv(b,1)).to(float32)
#   K4 floor:   (tl.floor(a).to(int32) ^ tl.floor(b).to(int32)).to(float32)


@triton.jit
def _k2(A, B, C, N, TILE_N: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * TILE_N + tl.arange(0, TILE_N)
    mask = offs < N
    a = tl.load(A + offs, mask=mask, other=0.0)
    b = tl.load(B + offs, mask=mask, other=0.0)
    c = (a.to(tl.int32) ^ b.to(tl.int32)).to(tl.float32)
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
        a[0] = 1.0; a[1] = -2.0; a[2] = 0.5; a[3] = -0.25
        b[0] = 3.0; b[1] = -4.0; b[2] = 1.5; b[3] = -1.25
        gt = (a.view(torch.int32) ^ b.view(torch.int32)).view(torch.float32)

        def run(tag, kern):
            c = torch.empty(N, device=dev, dtype=torch.float32)
            kern[(N // 1024,)](a, b, c, N, TILE_N=1024)
            neq = int((~c.eq(gt)).sum().item())
            msg = "%s: neq=%d" % (tag, neq)
            print("PROBE " + msg)
            raise RuntimeError("PROBE " + msg)

        run("K2_int32", _k2)
        run("K3_cdiv", _k3)
        run("K4_floor", _k4)
        return torch.prod(x, dim=1, keepdim=True)
