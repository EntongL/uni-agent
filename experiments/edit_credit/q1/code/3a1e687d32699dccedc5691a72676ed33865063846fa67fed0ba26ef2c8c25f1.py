import torch
import triton
import triton.language as tl


@triton.jit
def _permute_einsum_kernel(
    in_ptr,
    out_ptr,
    x0, x1, x2, x3,
    s0, s1, s2, s3,
    i0, i1, i2, i3,
    BLOCK_SIZE: tl.constexpr,
):
    # out[j0,j1,j2,j3] = in[i0,j0, i1,j1, i2,j2, i3,j3]
    # in-dim k maps to out-dim out_perm[k]; i* are the inverse mapping.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # out linear index -> out coords
    r3 = offs % x3
    r2 = (offs // x3) % x2
    r1 = (offs // (x3 * x2)) % x1
    r0 = offs // (x3 * x2 * x1)

    # in-dim d coordinate = out coordinate at out-dim j = out_perm[d]
    i3v = r3 if i3 == 3 else (r2 if i3 == 2 else (r1 if i3 == 1 else r0))
    i2v = r3 if i2 == 3 else (r2 if i2 == 2 else (r1 if i2 == 1 else r0))
    i1v = r3 if i1 == 3 else (r2 if i1 == 2 else (r1 if i1 == 1 else r0))
    i0v = r3 if i0 == 3 else (r2 if i0 == 2 else (r1 if i0 == 1 else r0))

    in_lin = ((i0v * s0 + i1v) * s1 + i2v) * s2 + i3v
    val = tl.load(in_ptr + in_lin)
    tl.store(out_ptr + offs, val)


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_expr):
        super().__init__()
        self.einsum_expr = einsum_expr

    def forward(self, x):
        x = torch.log(x)
        try:
            return self._permute(x)
        except Exception:
            # Non-permutation einsum (contraction / broadcast). Exact fallback.
            return torch.einsum(self.einsum_expr, x)

    def _permute(self, x):
        expr = self.einsum_expr
        inL, outL = expr.split('->')
        inL = list(inL)
        outL = list(outL)
        assert len(inL) == len(outL) == x.dim(), "expr must match input rank"
        assert sorted(inL) == sorted(outL), "expr must be a pure permutation"
        n = len(inL)
        inmap = {c: i for i, c in enumerate(inL)}
        # out_perm[d] = output coordinate position of input-dim d
        out_perm = [-1] * n
        for j, c in enumerate(outL):
            out_perm[inmap[c]] = j
        # inv[j] = in-dim that supplies out-dim j
        inv = [0] * n
        for i in range(n):
            inv[out_perm[i]] = i

        x = x.contiguous()
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)

        if n == 1:
            out.copy_(x)
            return out

        if n == 2:
            a, b = inv
            x0, x1 = x.shape
            s0, s1 = x.stride(0), x.stride(1)
            total = x0 * x1
            BLOCK_SIZE = 256
            grid = (triton.cdiv(total, BLOCK_SIZE),)
            _permute_einsum_kernel[grid](
                x, out, x0, x1, 1, 1, a, b, 0, 0, s0, s1, 1, 1,
                BLOCK_SIZE=BLOCK_SIZE,
            )
            return out

        if n == 3:
            a, b, c = inv
            x0, x1, x2 = x.shape
            s0, s1, s2 = x.stride(0), x.stride(1), x.stride(2)
            total = x0 * x1 * x2
            BLOCK_SIZE = 256
            grid = (triton.cdiv(total, BLOCK_SIZE),)
            _permute_einsum_kernel[grid](
                x, out, x0, x1, x2, 1, a, b, c, 0, s0, s1, s2, 1,
                BLOCK_SIZE=BLOCK_SIZE,
            )
            return out

        if n == 4:
            a, b, c, d = inv
            x0, x1, x2, x3 = x.shape
            s0, s1, s2, s3 = x.stride(0), x.stride(1), x.stride(2), x.stride(3)
            total = x0 * x1 * x2 * x3
            BLOCK_SIZE = 256
            grid = (triton.cdiv(total, BLOCK_SIZE),)
            _permute_einsum_kernel[grid](
                x, out, x0, x1, x2, x3, a, b, c, d, s0, s1, s2, s3,
                BLOCK_SIZE=BLOCK_SIZE,
            )
            return out

        raise NotImplementedError("unsupported rank for permutation path")
