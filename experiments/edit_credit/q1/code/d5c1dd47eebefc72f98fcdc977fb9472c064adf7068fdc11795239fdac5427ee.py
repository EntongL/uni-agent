import torch
import torch.nn as nn
import triton
import triton.language as tl


# Isolated HIR cast-semantics probe.  Each method is guarded by a Python
# constexpr so the HIR failure message names the *first* unsupported
# primitive, and the float->int / int->float round-trip exactness is surfaced
# via .item() scalars (which surface in the eval JSON error message).
#
#   M=1  bitcast:  (a.to(uint32) ^ b.to(uint32)).to(float32, bitcast=True)
#   M=2  int32:    (a.to(int32)  ^ b.to(int32)).to(float32)
#   M=3  cdiv:     (tl.cdiv(a,1) ^ tl.cdiv(b,1)).to(float32)
#   M=4  floor:    (tl.floor(a).to(int32) ^ tl.floor(b).to(int32)).to(float32)


@triton.jit
def _probe(A, B, C, N, M: tl.constexpr, TILE_N: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * TILE_N + tl.arange(0, TILE_N)
    mask = offs < N
    a = tl.load(A + offs, mask=mask, other=0.0)
    b = tl.load(B + offs, mask=mask, other=0.0)
    if M == 1:
        c = (a.to(tl.uint32) ^ b.to(tl.uint32)).to(tl.float32, bitcast=True)
    elif M == 2:
        c = (a.to(tl.int32) ^ b.to(tl.int32)).to(tl.float32)
    elif M == 3:
        c = (tl.cdiv(a, 1) ^ tl.cdiv(b, 1)).to(tl.float32)
    else:
        c = (tl.floor(a).to(tl.int32) ^ tl.floor(b).to(tl.int32)).to(tl.float32)
    tl.store(C + offs, c, mask=mask)


def _next_pow2(v):
    p = 1
    while p < v:
        p *= 2
    return p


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
        ai = a.view(torch.int32)
        bi = b.view(torch.int32)
        gt = (ai ^ bi).view(torch.float32)

        def run(M):
            c = torch.empty(N, device=dev, dtype=torch.float32)
            _probe[(N // 1024,)](a, b, c, N, M=M, TILE_N=1024)
            return int(torch.equal(c, gt)), int((~c.eq(gt)).sum().item())

        # M=1 known-bad -> isolate the float->uint32 bitcast primitive first.
        e1, n1 = run(1)
        print("PROBE M1 bitcast  eq=%d neq=%d" % (e1, n1))
        e2, n2 = run(2)
        print("PROBE M2 int32    eq=%d neq=%d" % (e2, n2))
        e3, n3 = run(3)
        print("PROBE M3 cdiv     eq=%d neq=%d" % (e3, n3))
        e4, n4 = run(4)
        print("PROBE M4 floor    eq=%d neq=%d" % (e4, n4))
        return torch.prod(x, dim=1, keepdim=True)
