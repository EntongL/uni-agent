import torch
import triton
import triton.language as tl


# x shape (M, N) contiguous. out shape (N,). sum over axis0 (rows).
@triton.jit
def _sum_axis0(X, Out, s0, s1, out_s0, M, N,
               BLOCK_R: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=X.dtype.element_ty)
    for r in range(0, M, BLOCK_R):
        offs_r = r + tl.arange(0, BLOCK_R)
        mask_r = offs_r < M
        ptr = X + offs_r[:, None] * s0 + offs_n[None, :] * s1
        mask = mask_r[:, None] & mask_n[None, :]
        x = tl.load(ptr, mask=mask, other=0.0)
        acc += tl.sum(x, axis=0)
    tl.store(Out + offs_n * out_s0, acc, mask=mask_n)


# x shape (M, N) contiguous. out shape (M,). sum over axis1 (cols).
@triton.jit
def _sum_axis1(X, Out, s0, s1, out_s0, M, N,
               BLOCK_R: tl.constexpr, BLOCK_M: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    acc = tl.zeros((BLOCK_M,), dtype=X.dtype.element_ty)
    for c in range(0, N, BLOCK_R):
        offs_c = c + tl.arange(0, BLOCK_R)
        mask_c = offs_c < N
        ptr = X + offs_m[:, None] * s0 + offs_c[None, :] * s1
        mask = mask_m[:, None] & mask_c[None, :]
        x = tl.load(ptr, mask=mask, other=0.0)
        acc += tl.sum(x, axis=1)
    tl.store(Out + offs_m * out_s0, acc, mask=mask_m)


# Generic: reduce the LAST axis of a contiguous 2D (E, R) tensor.
@triton.jit
def _sum_last(X, Out, R, E, BLOCK_R: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * R
    acc = tl.zeros((BLOCK_R,), dtype=X.dtype.element_ty)
    for k in range(0, R, BLOCK_R):
        offs = base + k + tl.arange(0, BLOCK_R)
        mask = offs < (base + R)
        x = tl.load(X + offs, mask=mask, other=0.0)
        acc += x
    tl.store(Out + pid, tl.sum(acc, axis=0))


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim
        self.shape = tuple(input_shape)

    def forward(self, x):
        ndim = x.dim()
        dim = self.dim
        if dim < 0:
            dim = dim + ndim

        out_shape = list(x.shape)
        del out_shape[dim]
        out_shape = torch.Size(out_shape)
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        if out.numel() == 0:
            return out

        x_cont = x.contiguous()
        sx = x_cont.stride()

        if ndim == 2:
            M, N = x_cont.shape
            if dim == 0:
                BLOCK_R, BLOCK_N = 64, 128
                grid = (triton.cdiv(N, BLOCK_N),)
                _sum_axis0[grid](x_cont, out, sx[0], sx[1], out.stride(0), M, N,
                                 BLOCK_R=BLOCK_R, BLOCK_N=BLOCK_N)
            else:
                BLOCK_R, BLOCK_M = 128, 128
                grid = (triton.cdiv(M, BLOCK_M),)
                _sum_axis1[grid](x_cont, out, sx[0], sx[1], out.stride(0), M, N,
                                 BLOCK_R=BLOCK_R, BLOCK_M=BLOCK_M)
            return out

        # Generic fallback: move `dim` to the last axis, then reduce it.
        perm = list(range(ndim))
        perm.append(perm.pop(dim))
        x_perm = x_cont.permute(perm).contiguous()
        R = x_perm.shape[-1]
        E = x_perm.numel() // R
        BLOCK_R = 64
        _sum_last[(E,)](x_perm, out, R, E, BLOCK_R=BLOCK_R)
        return out
