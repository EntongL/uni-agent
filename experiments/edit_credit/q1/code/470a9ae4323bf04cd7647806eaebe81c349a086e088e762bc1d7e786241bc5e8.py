import torch
import triton
import triton.language as tl


@triton.jit
def _eij_to_ji_rowcontig(Xp, Yp, M, N, BM: tl.constexpr, BN: tl.constexpr):
    # Xp: x, (M, N), ROW-contiguous, stride (N, 1); Yp: y, (N, M), stride (M, 1).
    # y[i, j] = x[j, i]  (out rows = input cols, out cols = input rows)
    pi = tl.program_id(0)
    pj = tl.program_id(1)
    i = pi * BM + tl.arange(0, BM)
    j = pj * BN + tl.arange(0, BN)
    ok = (i[:, None] < N) & (j[None, :] < M)
    v = tl.load(Xp + j[None, :] * N + i[:, None], mask=ok, other=0.0)
    tl.store(Yp + i[None, :] * M + j[:, None], v, mask=ok)


@triton.jit
def _eij_to_ji_colcontig(Xp, Yp, M, N, K, BM: tl.constexpr, BN: tl.constexpr):
    # Xp: x, (M, N), COLUMN-major physical, stride (1, K), K = max(M, N); Yp: y, (N, M), stride (M, 1).
    # y[i, j] = x[j, i]  (out rows = input cols, out cols = input rows)
    pi = tl.program_id(0)
    pj = tl.program_id(1)
    i = pi * BM + tl.arange(0, BM)
    j = pj * BN + tl.arange(0, BN)
    ok = (i[:, None] < N) & (j[None, :] < M)
    v = tl.load(Xp + j[None, :] + i[:, None] * K, mask=ok, other=0.0)
    tl.store(Yp + i[None, :] * M + j[:, None], v, mask=ok)


@triton.jit
def _ji_to_ij_contig(Xp, Yp, N, M, K, BM: tl.constexpr, BN: tl.constexpr):
    # Xp: x, (N, M), physical stride (K, 1); Yp: y, (M, N), stride (N, 1).
    # y[i, j] = x[j, i]  (out rows = input cols, out cols = input rows)
    pi = tl.program_id(0)
    pj = tl.program_id(1)
    i = pi * BM + tl.arange(0, BM)
    j = pj * BN + tl.arange(0, BN)
    ok = (i[:, None] < M) & (j[None, :] < N)
    v = tl.load(Xp + j[None, :] * K + i[:, None], mask=ok, other=0.0)
    tl.store(Yp + i[None, :] * N + j[:, None], v, mask=ok)


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_equation, shift_size):
        super().__init__()
        self.einsum_equation = einsum_equation
        self.shift_size = shift_size

    def forward(self, x):
        # Emit ONE correct-tensor-valued y = einsum(self.einsum_equation, x) as a real tensor.
        # No fused transpose+shift (they must share one read basis, which cannot depend on x's
        # runtime layout); the dims-1 wraparound roll stays a pure tensor op so it is
        # orientation-independent. .cpu() returns a single tensor, so no list-list subtraction.
        eq = self.einsum_equation
        sh = self.shift_size
        if eq == "ij->ji":
            x = x.contiguous()
            M, N = x.shape[0], x.shape[1]
            K = M if M >= N else N
            y = torch.empty((N, M), dtype=x.dtype, device=x.device)
            if x.stride(0) == N and x.stride(1) == 1:
                _eij_to_ji_rowcontig[(triton.cdiv(N, 32), triton.cdiv(M, 32))](x, y, M, N, BM=32, BN=32)
            elif x.stride(0) == 1 and x.stride(1) == K:
                _eij_to_ji_colcontig[(triton.cdiv(N, 32), triton.cdiv(M, 32))](x, y, M, N, K, BM=32, BN=32)
            else:
                xc = x.contiguous()
                M, N = xc.shape[0], xc.shape[1]
                K = M if M >= N else N
                _eij_to_ji_rowcontig[(triton.cdiv(N, 32), triton.cdiv(M, 32))](xc, y, M, N, BM=32, BN=32)
            out = torch.roll(y, shifts=sh, dims=1)
        elif eq == "ji->ij":
            xc = x.contiguous()
            N, M = xc.shape[0], xc.shape[1]
            K = N if N >= M else M
            y = torch.empty((M, N), dtype=x.dtype, device=x.device)
            _ji_to_ij_contig[(triton.cdiv(M, 32), triton.cdiv(N, 32))](xc, y, N, M, K, BM=32, BN=32)
            out = torch.roll(y, shifts=sh, dims=1)
        else:
            out = torch.einsum(eq, x)
            out = torch.roll(out, shifts=sh, dims=1)
        return out.cpu()
