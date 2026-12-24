import torch
import triton
import triton.language as tl


@triton.jit
def _log_einsum_kernel(xp, op,
                       n_in, n_out,
                       x_idx, x_dim,
                       out_dim,
                       in_off, out_off,
                       r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
                       n_r,
                       BLOCK_N: tl.constexpr):
    offs = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    valid = offs < n_out
    offs = tl.where(valid, offs, 0)

    rk = tl.zeros((BLOCK_N,), tl.float32)
    roff = tl.zeros((BLOCK_N,), tl.float32)
    for i in tl.static_range(n_in):
        pos = tl.load(x_idx + i)
        if pos >= 0:
            od = tl.load(out_dim + pos)
            rk = offs % od
            offs = offs // od
            roff = roff + rk * pos
    out_off_t = roff + out_off

    acc = tl.zeros((BLOCK_N,), tl.float32)
    for i in tl.static_range(n_in):
        pos = tl.load(x_idx + i)
        if pos < 0:
            rd = tl.load(x_dim + i)
            off = rk * r0
        elif pos == 0:
            off = rk * r1
        elif pos == 1:
            off = rk * r2
        elif pos == 2:
            off = rk * r3
        elif pos == 3:
            off = rk * r4
        elif pos == 4:
            off = rk * r5
        elif pos == 5:
            off = rk * r6
        elif pos == 6:
            off = rk * r7
        elif pos == 7:
            off = rk * r8
        elif pos == 8:
            off = rk * r9
        elif pos == 9:
            off = rk * r10
        elif pos == 10:
            off = rk * r11
        elif pos == 11:
            off = rk * r12
        elif pos == 12:
            off = rk * r13
        elif pos == 13:
            off = rk * r14
        elif pos == 14:
            off = rk * r15
        elif pos == 15:
            off = rk * r15
        else:
            off = rk * r15
        acc += tl.log(tl.load(xp + off))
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
    if x.dim() == 0:
        return None
    if len(in_letters) > 16:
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
    if n_r < 0:
        return None
    out_dim = [in_dim[idx[l]] for l in out_letters]
    x_idx = [-1] * len(in_letters)
    for i, l in enumerate(out_letters):
        x_idx[idx[l]] = i
    in_off = 1
    for l in in_letters:
        if l not in set(out_letters):
            in_off = in_off * in_dim[idx[l]]
    out_off = 1
    for l in out_letters:
        out_off = out_off * in_dim[idx[l]]
    return in_dim, out_dim, x_idx, n_r, in_off, out_off


def _launch(x, expr):
    spec = _build(x, expr)
    if spec is None:
        return None
    in_dim, out_dim, x_idx, n_r, in_off, out_off = spec
    n_in = len(in_dim)
    n_out = 1
    for d in out_dim:
        n_out = n_out * d
    dev = x.device
    xp = x.contiguous()
    out = torch.empty(tuple(out_dim), device=dev, dtype=x.dtype)
    op = out.reshape(-1)
    if n_out == 0:
        return out
    x_idx_t = torch.tensor(x_idx, device=dev, dtype=torch.int32)
    x_dim_t = torch.tensor(in_dim, device=dev, dtype=torch.int32)
    out_dim_t = torch.tensor(out_dim, device=dev, dtype=torch.int32)
    rk = [torch.tensor([float(v)], device=dev, dtype=torch.float32) for v in range(1, 17)]
    rk = rk[:16]
    BLOCK_N = 128
    grid = (triton.cdiv(n_out, BLOCK_N),)
    _log_einsum_kernel[grid](xp, op,
                             n_in, n_out,
                             x_idx_t, x_dim_t,
                             out_dim_t,
                             in_off, out_off,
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
        if r is not None:
            return r
        return torch.einsum(self.einsum_expr, torch.log(x))
