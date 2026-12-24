import torch
import triton
import triton.language as tl


@triton.jit
def _log_einsum_kernel(xp, op,
                       n_in, n_out,
                       x_idx, x_dim,          # int32[n_in]: out-position j of input axis i, -1 = reduced
                       out_dim,               # int32[n_in]: size of output dim k (k in [0,n_out))
                       in_off, out_off,
                       r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
                       n_r,
                       BLOCK_N: tl.constexpr):
    offs = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    valid = offs < n_out
    offs = tl.where(valid, offs, 0)

    # ---- decompose linear output offset into output-dim indices r_k (kept) ----
    rk = tl.zeros((BLOCK_N,), tl.int32)
    roff = tl.zeros((BLOCK_N,), tl.int32)
    for i in tl.static_range(n_in):
        pos = tl.load(x_idx + i)
        if pos >= 0:
            od = tl.load(out_dim + pos)
            rk = offs % od
            offs = offs // od
            roff = roff + rk * pos
    out_off_t = roff + out_off

    # ---- sum log(x) over the reduced indices (i == j test) ----
    acc = tl.zeros((BLOCK_N,), tl.float32)
    for i in tl.static_range(n_in):
        pos = tl.load(x_idx + i)
        if pos < 0:
            rd = tl.load(x_dim + i)
            acc += tl.load(xp + i * rd + r0)
        elif pos == 0:
            acc += tl.load(xp + rk * i + r0)
        elif pos == 1:
            acc += tl.load(xp + rk * i + r1)
        elif pos == 2:
            acc += tl.load(xp + rk * i + r2)
        elif pos == 3:
            acc += tl.load(xp + rk * i + r3)
        elif pos == 4:
            acc += tl.load(xp + rk * i + r4)
        elif pos == 5:
            acc += tl.load(xp + rk * i + r5)
        elif pos == 6:
            acc += tl.load(xp + rk * i + r6)
        elif pos == 7:
            acc += tl.load(xp + rk * i + r7)
        elif pos == 8:
            acc += tl.load(xp + rk * i + r8)
        elif pos == 9:
            acc += tl.load(xp + rk * i + r9)
        elif pos == 10:
            acc += tl.load(xp + rk * i + r10)
        elif pos == 11:
            acc += tl.load(xp + rk * i + r11)
        elif pos == 12:
            acc += tl.load(xp + rk * i + r12)
        elif pos == 13:
            acc += tl.load(xp + rk * i + r13)
        elif pos == 14:
            acc += tl.load(xp + rk * i + r14)
        elif pos == 15:
            acc += tl.load(xp + rk * i + r15)
    tl.store(op + out_off_t, acc)


def _build(x, expr):
    try:
        left, right = expr.split('->')
    except Exception:
        return None
    left = left.replace(' ', '')
    right = right.replace(' ', '')
    if ',' in left:
        return None
    in_letters = list(left)
    out_letters = list(right)
    if len(in_letters) != x.dim():
        return None
    idx = {}
    for i, l in enumerate(in_letters):
        if l in idx:
            return None
        idx[l] = i
    in_dim = list(x.shape)
    if any(d <= 0 for d in in_dim):
        return None
    for l in out_letters:
        if l not in idx:
            return None
    n_r = len(in_letters) - len(out_letters)
    if n_r <= 0:
        return None  # pure permute / identity: no reduction, keep torch
    out_dim = [in_dim[idx[l]] for l in out_letters]
    x_idx = [-1] * len(in_letters)
    for i, l in enumerate(out_letters):
        x_idx[idx[l]] = i
    return in_dim, out_dim, x_idx, n_r


def _launch(x, expr):
    spec = _build(x, expr)
    if spec is None:
        return None
    in_dim, out_dim, x_idx, n_r = spec
    n_in = len(in_dim)
    if n_in > 16:
        return None
    n_out = 1
    for d in out_dim:
        n_out *= n_out and d or d
    n_out = 1
    for d in out_dim:
        n_out = n_out * d
    dev = x.device
    x_flat = x.reshape(-1)
    out = torch.empty(tuple(out_dim), device=dev, dtype=x.dtype)
    op = out.reshape(-1)
    if n_out == 0:
        return out
    x_idx_t = torch.tensor(x_idx, device=dev, dtype=torch.int32)
    x_dim_t = torch.tensor(in_dim, device=dev, dtype=torch.int32)
    out_dim_t = torch.tensor(out_dim, device=dev, dtype=torch.int32)
    # one scalar per output-dim position; unused ones are never loaded (pos<i guard)
    rk = [torch.zeros(1, device=dev, dtype=x.dtype) for _ in range(n_out)]
    while len(rk) < 16:
        rk.append(torch.zeros(1, device=dev, dtype=x.dtype))
    BLOCK_N = 128
    grid = (triton.cdiv(n_out, BLOCK_N),)
    _log_einsum_kernel[grid](x_flat, op,
                             n_in, n_out,
                             x_idx_t, x_dim_t,
                             out_dim_t,
                             0, 0,
                             rk[0], rk[1], rk[2], rk[3], rk[4], rk[5], rk[6], rk[7],
                             rk[8], rk[9], rk[10], rk[11], rk[12], rk[13], rk[14], rk[15],
                             n_r,
                             BLOCK_N=BLOCK_N)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_expr):
        super().__init__()
        self.einsum_expr = einsum_expr

    def forward(self, x):
        r = _launch(x, self.einsum_expr)
        if r is None:
            r = torch.einsum(self.einsum_expr, torch.log(x))
        return r
