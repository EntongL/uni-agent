import torch
import triton
import triton.language as tl


@triton.jit
def _log_permute_kernel(x_ptr, y_ptr, M, N,
                        TRANSPOSE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # x: contiguous row-major (M, N) tensor. y: contiguous (N, M) tensor.
    # Writes y[n, m] = log(x[m, n]) via pointer arithmetic (no .T / permute view).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    om = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    on = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (om[:, None] < M) & (on[None, :] < N)
    x = tl.load(x_ptr + om[:, None] * N + on[None, :], mask=mask, other=0.0)
    lv = tl.log(x)
    if TRANSPOSE:
        tl.store(y_ptr + on[:, None] * M + om[None, :], lv, mask=mask)
    else:
        tl.store(y_ptr + om[:, None] * N + on[None, :], lv, mask=mask)


def _single_perm(expr):
    if not isinstance(expr, str):
        return None
    body = expr.split("->", 1)
    lhs = body[0]
    rhs = body[1] if len(body) == 2 else lhs
    terms = [t for t in lhs.split(",") if t]
    if len(terms) != 1:
        return None
    inl = "".join(c for c in terms[0] if c.isalpha())
    outl = "".join(c for c in rhs if c.isalpha())
    if len(inl) != len(outl) or len(set(inl)) != len(inl):
        return None
    perm = [inl.index(c) for c in outl]
    if sorted(perm) != list(range(len(perm))):
        return None
    return perm


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_expr="ij->ji"):
        super().__init__()
        self.einsum_expr = einsum_expr
        self._perm = _single_perm(einsum_expr)

    def forward(self, x):
        perm = self._perm
        if perm == [1, 0] and x.dim() == 2:
            M, N = x.shape
            out = torch.empty((N, M), device=x.device, dtype=x.dtype)
            BM = BN = 32
            grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
            _log_permute_kernel[grid](x, out, M, N, TRANSPOSE=True, BLOCK_M=BM, BLOCK_N=BN)
            return out.clone()
        if perm == [0, 1] and x.dim() == 2:
            M, N = x.shape
            out = torch.empty((M, N), device=x.device, dtype=x.dtype)
            BM = BN = 32
            grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
            _log_permute_kernel[grid](x, out, M, N, TRANSPOSE=False, BLOCK_M=BM, BLOCK_N=BN)
            return out.clone()
        return torch.einsum(self.einsum_expr, torch.log(x))
