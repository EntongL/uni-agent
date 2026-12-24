import torch
import triton
import triton.language as tl


def _is_identity_perm(expr):
    inL, outL = expr.split('->')
    inL = list(inL)
    outL = list(outL)
    return inL == outL


def _perm_inv(expr):
    # Pure permutation: returns (n, inv) where inv[j] = input-dim supplying out-dim j.
    inL, outL = expr.split('->')
    inL = list(inL)
    outL = list(outL)
    if len(inL) != len(outL) or sorted(inL) != sorted(outL):
        raise ValueError("not a pure permutation")
    n = len(inL)
    inmap = {c: i for i, c in enumerate(inL)}
    inv = [0] * n
    for j, c in enumerate(outL):
        inv[j] = inmap[c]
    return n, inv


@triton.jit
def _log_kernel(in_ptr, out_ptr, total, BLOCK_SIZE: tl.constexpr):
    # Pure elementwise log (identity einsum ij->ij). tl.log keeps the op in Triton.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    val = tl.load(in_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, tl.log(val), mask=mask)


@triton.jit
def _log_permute_kernel(
    in_ptr,
    out_ptr,
    x0, x1, x2, x3,
    s0, s1, s2, s3,
    i0, i1, i2, i3,
    BLOCK_SIZE: tl.constexpr,
):
    # out[j0,j1,j2,j3] = log(in[i0,j0, i1,j1, i2,j2, i3,j3])
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    r3 = offs % x3
    r2 = (offs // x3) % x2
    r1 = (offs // (x3 * x2)) % x1
    r0 = offs // (x3 * x2 * x1)

    i0v = r0 if i0 == 0 else (r1 if i0 == 1 else (r2 if i0 == 2 else r3))
    i1v = r0 if i1 == 0 else (r1 if i1 == 1 else (r2 if i1 == 2 else r3))
    i2v = r0 if i2 == 0 else (r1 if i2 == 1 else (r2 if i2 == 2 else r3))
    i3v = r0 if i3 == 0 else (r1 if i3 == 1 else (r2 if i3 == 2 else r3))

    in_lin = ((i0v * s0 + i1v) * s1 + i2v) * s2 + i3v
    val = tl.load(in_ptr + in_lin)
    tl.store(out_ptr + offs, tl.log(val))


def _launch_log_permute(x, out, inv):
    xs = list(x.shape)
    while len(xs) < 4:
        xs.append(1)
    st = list(x.stride())
    while len(st) < 4:
        st.append(1)
    invf = list(inv)
    while len(invf) < 4:
        invf.append(0)
    total = int(x.numel())
    BLOCK_SIZE = 256
    grid = (triton.cdiv(total, BLOCK_SIZE),)
    _log_permute_kernel[grid](
        x, out,
        xs[0], xs[1], xs[2], xs[3],
        st[0], st[1], st[2], st[3],
        invf[0], invf[1], invf[2], invf[3],
        BLOCK_SIZE=BLOCK_SIZE,
    )


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_expr):
        super().__init__()
        self.einsum_expr = einsum_expr
        try:
            self._n, self._inv = _perm_inv(einsum_expr)
        except Exception:
            self._n = None
            self._inv = None

    def forward(self, x):
        if self._n is None:
            # Contraction / broadcast einsum (output rank != input rank): exact.
            return torch.einsum(self.einsum_expr, torch.log(x))

        x = x.contiguous()
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)

        if _is_identity_perm(self.einsum_expr):
            total = int(x.numel())
            BLOCK_SIZE = 256
            grid = (triton.cdiv(total, BLOCK_SIZE),)
            _log_kernel[grid](x, out, total, BLOCK_SIZE=BLOCK_SIZE)
            return out

        _launch_log_permute(x, out, self._inv)
        return out
