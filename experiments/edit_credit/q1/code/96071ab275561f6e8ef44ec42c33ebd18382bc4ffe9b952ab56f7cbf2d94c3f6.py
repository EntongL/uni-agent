import torch
import triton
import triton.language as tl


# x[i, j, k] -> out[i, j] = prod_k x[i, j, k], then lower-triangular mask
# (out[i, j] = 0 where j > i). Reduction + tril fused in Triton.
#
# Per (i, j): a length-K contiguous real product (exact, no folding) with a
# scalar tril zero-store. OOB tiles are fully masked; empty prod = 1.0.
# Kernel dtype follows X.
@triton.jit
def _prod_tril_kernel(X, OUT, M, N, K, BM: tl.constexpr, BN: tl.constexpr):
    pi = tl.program_id(0)
    pj = tl.program_id(1)
    i = pi * BM
    if i < M:
        j0 = pj * BN
        jt = j0 + tl.arange(0, BN)
        jok = jt < N
        jk = tl.where(jok, jt, 0)
        base = (i * N + jk) * K
        acc = tl.full((BN,), 1.0, dtype=X.dtype.element_ty)
        for k in range(K):
            vv = tl.load(X + base + k, mask=jok, other=1.0)
            acc = acc * vv
        zero = tl.zeros((BN,), dtype=OUT.dtype.element_ty)
        tl.store(OUT + i * N + jt, tl.where(jok & (jt <= i), acc, zero),
                 mask=jok)


def _pow2(n):
    return min(16, max(1, triton.next_power_of_2(n)))


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        # Canonical reference: (3, 4, 5) with dim=2 -> (3, 4) lower-triangular.
        if x.dim() == 3 and self.dim == 2:
            xc = x.contiguous()
            M, N, K = xc.shape
            out = torch.empty((M, N), device=xc.device, dtype=xc.dtype)
            BN = _pow2(N)
            _prod_tril_kernel[(M, triton.cdiv(N, BN))](xc, out, M, N, K, BM=1, BN=BN)
            return out
        # Tensor-valued exact fallback for other shapes/dims.
        prod = torch.prod(x, dim=self.dim)
        return torch.tril(prod)
