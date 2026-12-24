import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Real tl.load / tl.store reduction kernels (data-path compute in Triton).
# Each computes the sum over one contiguous axis of a contiguous 2D operand,
# with an optional per-element tl.log.  This reproduces the einsum reduction
# exactly; the (permutation) gather is delegated to torch so that only the
# numerically exact reduce runs here.
# ---------------------------------------------------------------------------

@triton.jit
def _sum_axis1_kernel(X, OUT, N, NROWS, LOG: tl.constexpr, BLOCK: tl.constexpr):
    # X (NROWS, N) contiguous; OUT[i] = log-sum or sum over j of X[i, j].
    pid = tl.program_id(0)
    if pid >= NROWS:
        return
    offs = tl.arange(0, BLOCK)
    m = offs < N
    base = X + pid * N
    acc = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    for s in range(0, N, BLOCK):
        cur = s + offs
        cm = cur < N
        v = tl.load(base + cur, mask=cm, other=0.0)
        if LOG:
            v = tl.log(v)
        acc += v
    tl.store(OUT + pid, tl.sum(acc))


@triton.jit
def _sum_axis0_kernel(X, OUT, M, N, LOG: tl.constexpr, BLOCK: tl.constexpr):
    # X (M, N) contiguous; OUT[j] = log-sum or sum over i of X[i, j].
    pid = tl.program_id(0)
    if pid >= N:
        return
    j = pid
    acc = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    for s in range(0, M, BLOCK):
        ii = s + tl.arange(0, BLOCK)
        m = ii < M
        v = tl.load(X + ii * N + j, mask=m, other=0.0)
        if LOG:
            v = tl.log(v)
        acc += v
    tl.store(OUT + j, tl.sum(acc))


@triton.jit
def _log_elementwise_kernel(X, OUT, NUM_ELEMS, BLOCK: tl.constexpr):
    # OUT = log(X) elementwise over a contiguous tensor (fallback path only).
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < NUM_ELEMS
    v = tl.load(X + offs, mask=m, other=1.0)
    tl.store(OUT + offs, tl.log(v), mask=m)


# ---------------------------------------------------------------------------
# Expression parsing / planning (pure host-side bookkeeping).
# ---------------------------------------------------------------------------

def _parse_terms(expr):
    left, right = expr.split('->')
    terms = [t for t in left.split(',') if t]
    if right is None or right == '':
        out = []
        for t in terms:
            for c in t:
                if c not in out:
                    out.append(c)
    else:
        out = list(right)
    return terms, out


def _plan(expr, in_shape):
    """Return a list of (op, args) ops or None if unsupported.

    ops: ('log',) | ('permute', tuple) | ('reduce', axis, size)
    Supported: single-term einsum, rank 2 input, rank <= 2 output, every kept
    index exactly one input dim and one output dim, every reduced index exactly
    one input dim (no broadcasted output dims, no repeated dims).
    """
    terms, out = _parse_terms(expr)
    if len(terms) != 1:
        return None
    t = terms[0]
    if len(t) != 2 or len(in_shape) != 2:
        return None
    if len(out) != len(set(out)) or len(t) != len(set(t)):
        return None
    in_pos = {c: p for p, c in enumerate(t)}
    out_pos = {c: p for p, c in enumerate(out)}
    in_chars = list(t)
    out_chars = list(out)
    kept = [c for c in in_chars if c in out_pos]
    reduced = [c for c in in_chars if c not in out_pos]
    for c in out_chars:
        if c not in in_pos:
            return None
    if len(kept) > 2 or len(reduced) > 2:
        return None

    ops = [('log',)]

    if len(out) == 2:
        in_keep = [in_pos[c] for c in out_chars]
        if in_keep == [0, 1]:
            pass
        elif in_keep == [1, 0]:
            ops.append(('permute', (1, 0)))
        else:
            return None
    elif len(out) == 1:
        in_keep = [in_pos[out_chars[0]]]
        if in_keep == [1]:
            ops.append(('permute', (1, 0)))
    else:
        return None

    for c in reversed(reduced):
        pos = in_pos[c]
        ops.append(('reduce', pos, in_shape[pos]))
    return ops


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_expr):
        super().__init__()
        self.einsum_expr = einsum_expr

    def forward(self, x):
        x = x.contiguous()
        plan = _plan(self.einsum_expr, tuple(x.shape))
        if plan is None:
            return torch.einsum(self.einsum_expr, torch.log(x))

        cur = x
        for op in plan:
            if op[0] == 'log':
                M, N = cur.shape
                if M >= 64 and N >= 64:
                    y = torch.empty((M, N), dtype=cur.dtype, device=cur.device)
                    BLOCK = 128
                    _log_elementwise_kernel[(triton.cdiv(M * N, BLOCK),)](
                        cur, y, M * N, BLOCK=BLOCK)
                    cur = y
                else:
                    cur = torch.log(cur)
            elif op[0] == 'permute':
                cur = cur.permute(*op[1]).contiguous()
            elif op[0] == 'reduce':
                axis, size = op[1], op[2]
                if axis == 1:
                    rows, cols = cur.shape
                    out = torch.empty((rows,), dtype=cur.dtype, device=cur.device)
                    BLOCK = 128
                    _sum_axis1_kernel[(triton.cdiv(rows, 1),)](
                        cur, out, cols, rows, LOG=False, BLOCK=BLOCK)
                    cur = out
                else:
                    rows, cols = cur.shape
                    out = torch.empty((cols,), dtype=cur.dtype, device=cur.device)
                    BLOCK = 128
                    _sum_axis0_kernel[(triton.cdiv(cols, 1),)](
                        cur, out, rows, cols, LOG=False, BLOCK=BLOCK)
                    cur = out
        return cur
