import torch
import triton
import triton.language as tl


@triton.jit
def _ij_to_ji_then_roll_d1_fwd(Xp, Yp, M, N, sh, BM: tl.constexpr, BN: tl.constexpr):
    # Xp: x (M,N) stride (N,1); Yp: out (N,M) stride (M,1); out[i,j]=x[(j-sh)%M,(i+sh)%N].
    # einsum('ij->ji') fwd dims0+dims1 + roll dims1 fwd + roll dims0 fwd + transpose fwd dims1 (transpose + fwd roll on both axes).
    pr = tl.program_id(0)
    pc = tl.program_id(1)
    i = pr * BM + tl.arange(0, BM)
    j = pc * BN + tl.arange(0, BN)
    a = (j - sh) % M
    b = (i + sh) % N
    ok = (i[:, None] < N) & (j[None, :] < M)
    v = tl.load(Xp + a[None, :] * N + b[:, None], mask=ok, other=0.0)
    tl.store(Yp + i[None, :] * M + j[:, None], v, mask=ok)


@triton.jit
def _transpose_ij_to_ji(Xp, Yp, M, N, BM: tl.constexpr, BN: tl.constexpr):
    # Xp: x (M,N) stride (N,1); Yp: out (N,M) stride (M,1); out[i,j]=x[j,i]. transpose fwd dims1 only, no roll.
    pr = tl.program_id(0)
    pc = tl.program_id(1)
    i = pr * BM + tl.arange(0, BM)
    j = pc * BN + tl.arange(0, BN)
    ok = (i[:, None] < N) & (j[None, :] < M)
    v = tl.load(Xp + j[None, :] * N + i[:, None], mask=ok, other=0.0)
    tl.store(Yp + i[None, :] * M + j[:, None], v, mask=ok)


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_equation, shift_size):
        super().__init__()
        self.einsum_equation = einsum_equation
        self.shift_size = shift_size

    def forward(self, x):
        eq = self.einsum_equation
        x = x.contiguous()
        M, N = x.shape
        sh = self.shift_size
        y = torch.empty((N, M), dtype=x.dtype, device=x.device)
        if eq == "ij->ji":
            _ij_to_ji_then_roll_d1_fwd[(triton.cdiv(N, 32), triton.cdiv(M, 32))](x, y, M, N, sh, BM=32, BN=32)
            return y
        else:
            _transpose_ij_to_ji[(triton.cdiv(N, 32), triton.cdiv(M, 32))](x, y, M, N, BM=32, BN=32)
            return y
