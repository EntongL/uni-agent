import torch
import triton
import triton.language as tl


@triton.jit
def _log_permute_kernel(x_ptr, y_ptr, M, N,
                        TRANSPOSE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # x is row-major (M, N); y has the same dtype/device.
    #   TRANSPOSE: y (N, M) with y[n, m] = log(x[m, n])   (e.g. "ij->ji")
    #   else:      y (M, N) with y[m, n] = log(x[m, n])   (e.g. "ij->ij")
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


def _permutation(expr):
    """Return the axis permutation encoded by a single-term einsum expr, else None.

    Only single-term expressions with all-distinct labels are recognised, which
    is exactly the set where a permute of the raw tensor equals torch.einsum.
    """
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
        self._perm = _permutation(einsum_expr)

    def forward(self, x):
        perm = self._perm
        if perm is not None and x.dim() == len(perm):
            shape = tuple(x.shape[a] for a in perm)
            out = torch.empty(shape, device=x.device, dtype=x.dtype)
            if perm == list(range(len(perm))):
                BM = BN = 32
                grid = (triton.cdiv(x.shape[0], BM), triton.cdiv(x.shape[1], BN))
                _log_permute_kernel[grid](x, out, x.shape[0], x.shape[1],
                                          TRANSPOSE=False, BLOCK_M=BM, BLOCK_N=BN)
            elif len(perm) == 2 and perm == [1, 0]:
                M, N = x.shape
                BM = BN = 32
                grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
                _log_permute_kernel[grid](x, out, M, N,
                                          TRANSPOSE=True, BLOCK_M=BM, BLOCK_N=BN)
            else:
                # Faithful fallback: exactly the reference computation.
                return torch.einsum(self.einsum_expr, torch.log(x))
            return out
        # Faithful fallback: exactly the reference computation.
        return torch.einsum(self.einsum_expr, torch.log(x))
