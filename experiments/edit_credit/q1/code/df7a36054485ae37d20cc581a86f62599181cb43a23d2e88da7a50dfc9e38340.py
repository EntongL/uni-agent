import torch
import triton
import triton.language as tl


@triton.jit
def _log_transpose_kernel(
    x_ptr, out_ptr,
    M, N,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    vals = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask)
    vals = tl.math.log(vals.to(tl.float32))
    tl.store(out_ptr + offs_n[:, None] * M + offs_m[None, :], vals, mask=mask)


def _parse_einsum(expr):
    if not isinstance(expr, str):
        return None
    expr = expr.strip()
    if "->" in expr:
        lhs, rhs = expr.split("->", 1)
    else:
        lhs, rhs = expr, None
    lhs = lhs.strip()
    rhs = rhs.strip() if rhs is not None else None
    tokens = [t for t in lhs.split(",") if t.strip() != ""]
    if len(tokens) != 1:
        return None
    in_labels = tokens[0].strip()
    out_labels = in_labels if rhs is None else rhs
    if len(in_labels) != len(out_labels):
        return None
    perm = []
    seen = set()
    for c in in_labels:
        if c in seen:
            return None
        seen.add(c)
        if c not in out_labels:
            return None
        perm.append(in_labels.index(c))
    if set(out_labels) != seen:
        return None
    return perm


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_expr="ij->ji"):
        super().__init__()
        self.einsum_expr = einsum_expr
        self._perm = _parse_einsum(einsum_expr)

    def forward(self, x):
        perm = self._perm
        if perm is not None and x.dim() == 2 and perm == [1, 0]:
            M, N = x.shape
            x = x.contiguous()
            out = torch.empty((N, M), device=x.device, dtype=x.dtype)
            BLOCK_M = 32
            BLOCK_N = 32
            grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
            _log_transpose_kernel[grid](
                x, out, M, N,
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            )
            return out
        # Faithful general path: log(x) then the same einsum the reference runs.
        y = torch.log(x)
        y = torch.einsum(self.einsum_expr, y)
        return y
