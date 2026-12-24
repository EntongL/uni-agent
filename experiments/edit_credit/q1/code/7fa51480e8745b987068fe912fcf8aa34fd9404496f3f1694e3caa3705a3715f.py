import torch
import triton
import triton.language as tl


@triton.jit
def _sum_reduce_kernel(x_ptr, out_ptr, M, N,
                       DIM,
                       BLOCK_A: tl.constexpr,
                       BLOCK_B: tl.constexpr):
    # 2D input [M, N]. DIM selects the reduction axis (0 -> sum over M,
    # 1 -> sum over N). A single kernel handles both so exactly one kernel
    # is compiled and launched per forward.
    pa = tl.program_id(0)
    pb = tl.program_id(1)

    if DIM == 0:
        # output[j] = sum_i x[i, j]; grid = (1, cdiv(N, BLOCK_B))
        j = pb * BLOCK_B + tl.arange(0, BLOCK_B)
        jm = tl.arange(0, BLOCK_B) < N
        acc = tl.zeros((BLOCK_A, BLOCK_B), dtype=x_ptr.dtype.element_ty)
        for i in tl.range(0, M, BLOCK_A):
            ia = i + tl.arange(0, BLOCK_A)
            im = tl.arange(0, BLOCK_A) < M
            offs = ia[:, None] * N + j[None, :]
            v = tl.load(x_ptr + offs, mask=im[:, None] & jm[None, :], other=0.0)
            acc += v
        res = tl.sum(acc, axis=0)
        tl.store(out_ptr + pb * BLOCK_B + tl.arange(0, BLOCK_B), res, mask=jm)
    else:
        # output[i] = sum_j x[i, j]; grid = (cdiv(M, BLOCK_A), 1)
        i = pa * BLOCK_A + tl.arange(0, BLOCK_A)
        im = tl.arange(0, BLOCK_A) < M
        acc = tl.zeros((BLOCK_A, BLOCK_B), dtype=x_ptr.dtype.element_ty)
        for j in tl.range(0, N, BLOCK_B):
            jb = j + tl.arange(0, BLOCK_B)
            jm = tl.arange(0, BLOCK_B) < N
            offs = i[:, None] * N + jb[None, :]
            v = tl.load(x_ptr + offs, mask=im[:, None] & jm[None, :], other=0.0)
            acc += v
        res = tl.sum(acc, axis=1)
        tl.store(out_ptr + pa * BLOCK_A + tl.arange(0, BLOCK_A), res, mask=im)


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
            BB = 128
            BA = 16
            grid = (1, triton.cdiv(N, BB))
        else:
            out = torch.empty((M,), device=x.device, dtype=x.dtype)
            BA = 128
            BB = 16
            grid = (triton.cdiv(M, BA), 1)
        _sum_reduce_kernel[grid](x, out, M, N, d,
                                 BLOCK_A=BA, BLOCK_B=BB)
        return out
