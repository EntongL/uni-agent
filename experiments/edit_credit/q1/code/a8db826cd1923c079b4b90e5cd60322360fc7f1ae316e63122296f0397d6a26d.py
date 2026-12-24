import torch
import triton
import triton.language as tl


@triton.jit
def _sum_reduce_kernel(x_ptr, out_ptr, M, N,
                       DIM,
                       BA: tl.constexpr, BB: tl.constexpr):
    # 2D input [M, N]. DIM selects the reduction axis (0 -> sum over M,
    # 1 -> sum over N). One kernel handles both dims so a single kernel is
    # compiled and launched per forward. Per-branch temporaries are hoisted
    # into shared scalars so no SSA variable leaks across the branches.
    pa = tl.program_id(0)
    pb = tl.program_id(1)

    if DIM == 0:
        # output[j] = sum_i x[i, j];  grid = (1, cdiv(N, BB))
        j0 = pb * BB
        jm = tl.arange(0, BB) < N
        out_idx = j0 + tl.arange(0, BB)
        acc = tl.zeros((BA, BB), dtype=x_ptr.dtype.element_ty)
        for k in tl.range(0, M, BA):
            offs = (k + tl.arange(0, BA))[:, None] * N + (j0 + tl.arange(0, BB))[None, :]
            acc += tl.load(x_ptr + offs, mask=(tl.arange(0, BA)[:, None] < M) & jm[None, :], other=0.0)
        tl.store(out_ptr + out_idx, tl.sum(acc, axis=0), mask=jm)
    else:
        # output[i] = sum_j x[i, j];  grid = (cdiv(M, BA), 1)
        i0 = pa * BA
        im = tl.arange(0, BA) < M
        out_idx = i0 + tl.arange(0, BA)
        acc = tl.zeros((BA, BB), dtype=x_ptr.dtype.element_ty)
        for k in tl.range(0, N, BB):
            offs = (i0 + tl.arange(0, BA))[:, None] * N + (k + tl.arange(0, BB))[None, :]
            acc += tl.load(x_ptr + offs, mask=im[:, None] & (tl.arange(0, BB)[None, :] < N), other=0.0)
        tl.store(out_ptr + out_idx, tl.sum(acc, axis=1), mask=im)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim
        self.input_shape = tuple(input_shape)

    def forward(self, x):
        M = x.shape[0]
        N = x.shape[1]
        d = self.dim % x.dim()
        if d == 0:
            out = torch.empty((N,), device=x.device, dtype=x.dtype)
            BA, BB = 16, 128
            grid = (1, triton.cdiv(N, BB))
        else:
            out = torch.empty((M,), device=x.device, dtype=x.dtype)
            BA, BB = 128, 16
            grid = (triton.cdiv(M, BA), 1)
        _sum_reduce_kernel[grid](x, out, M, N, d, BA=BA, BB=BB)
        return out
