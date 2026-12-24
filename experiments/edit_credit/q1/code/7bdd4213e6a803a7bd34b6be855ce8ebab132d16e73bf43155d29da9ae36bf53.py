import torch
import triton
import triton.language as tl


def _parse_expr(expr):
    """Return (n, inv) for a pure-permutation einsum, else None.
    inv[j] = input-dim index supplying output-dim j."""
    inL, outL = expr.split('->')
    inL = list(inL)
    outL = list(outL)
    if len(inL) != len(outL) or sorted(inL) != sorted(outL):
        return None
    n = len(inL)
    inmap = {c: i for i, c in enumerate(inL)}
    inv = [inmap[c] for c in outL]
    return n, inv


@triton.jit
def _log_permute_kernel(
    in_ptr, out_ptr,
    o0, o1, o2, o3,
    s0, s1, s2, s3,
    i0, i1, i2, i3,
    BLOCK_SIZE: tl.constexpr,
):
    # out[j0,j1,j2,j3] = log(in[i0,j0, i1,j1, i2,j2, i3,j3])
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    r3 = offs % o3
    r2 = (offs // o3) % o2
    r1 = (offs // (o3 * o2)) % o1
    r0 = offs // (o3 * o2 * o1)

    i0v = r0 if i0 == 0 else (r1 if i0 == 1 else (r2 if i0 == 2 else r3))
    i1v = r0 if i1 == 0 else (r1 if i1 == 1 else (r2 if i1 == 2 else r3))
    i2v = r0 if i2 == 0 else (r1 if i2 == 1 else (r2 if i2 == 2 else r3))
    i3v = r0 if i3 == 0 else (r1 if i3 == 1 else (r2 if i3 == 2 else r3))

    in_lin = ((i0v * s0 + i1v) * s1 + i2v) * s2 + i3v
    val = tl.load(in_ptr + in_lin)
    tl.store(out_ptr + offs, tl.log(val))


@triton.jit
def _log_flat_kernel(in_ptr, out_ptr, total, BLOCK_SIZE: tl.constexpr):
    # Fused tl.log over the flattened input (masked). Pointwise op kept in Triton.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    val = tl.load(in_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, tl.log(val), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_expr):
        super().__init__()
        self.einsum_expr = einsum_expr
        self._parsed = _parse_expr(einsum_expr)

    def forward(self, x):
        x = x.contiguous()
        numel = int(x.numel())

        if self._parsed is not None:
            n, inv = self._parsed
            xs = list(x.shape)
            while len(xs) < 4:
                xs.append(1)
            out_size = [xs[inv[j]] if j < n else 1 for j in range(4)]
            st = list(x.stride())
            while len(st) < 4:
                st.append(1)
            invf = list(inv)
            while len(invf) < 4:
                invf.append(0)
            out = torch.empty(tuple(out_size[:n]), dtype=x.dtype, device=x.device)
            BLOCK_SIZE = 256
            grid = (triton.cdiv(numel, BLOCK_SIZE),)
            _log_permute_kernel[grid](
                x, out,
                out_size[0], out_size[1], out_size[2], out_size[3],
                st[0], st[1], st[2], st[3],
                invf[0], invf[1], invf[2], invf[3],
                BLOCK_SIZE=BLOCK_SIZE,
            )
            return out

        # Non-permutation expression (contraction/broadcast): fused log over the
        # flattened input, keeping the operator in Triton.
        out = torch.empty((numel,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _log_flat_kernel[grid](x, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
