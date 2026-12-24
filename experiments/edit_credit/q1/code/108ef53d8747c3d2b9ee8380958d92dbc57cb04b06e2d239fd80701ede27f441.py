import torch
import triton
import triton.language as tl


@triton.jit
def _sum_reduce_kernel(X, OUT, M, N,
                       RLEN,
                       BLOCK_OUT: tl.constexpr,
                       BLOCK_R: tl.constexpr,
                       AXIS: tl.constexpr):
    # 2D row-major X[M, N]. Reduce along AXIS (0 or 1) into OUT.
    # OUT length = N if AXIS==0 else M.
    # Each program handles a BLOCK_OUT chunk of the output axis and loops
    # over the reduction axis in BLOCK_R tiles.
    pid = tl.program_id(0)
    offs_out = pid * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    offs_r = tl.arange(0, BLOCK_R)
    out_mask = offs_out < RLEN
    acc = tl.zeros((BLOCK_OUT,), dtype=X.dtype.element_ty)
    for r0 in range(0, N if AXIS == 1 else M, BLOCK_R):
        r = r0 + offs_r
        if AXIS == 0:
            # out index is the column (N), reduction index is the row (M)
            ptr = X + r[:, None] * N + offs_out[None, :]
            rmask = (r < M)[:, None] & (offs_out < N)[None, :]
            v = tl.load(ptr, mask=rmask, other=0.0)
            acc += tl.sum(v, 0)
        else:
            # out index is the row (M), reduction index is the column (N)
            ptr = X + offs_out[:, None] * N + r[None, :]
            rmask = (offs_out < M)[:, None] & (r < N)[None, :]
            v = tl.load(ptr, mask=rmask, other=0.0)
            acc += tl.sum(v, 1)
    tl.store(OUT + offs_out, acc, mask=out_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        dim = self.dim
        M, N = x.shape[0], x.shape[1]
        if dim == 0:
            out_len = N
            BLOCK_OUT = 128
            BLOCK_R = 64
            RLEN = N
        else:
            out_len = M
            BLOCK_OUT = 64
            BLOCK_R = 128
            RLEN = M
        out = torch.empty((out_len,), device=x.device, dtype=x.dtype)
        grid = (triton.cdiv(out_len, BLOCK_OUT),)
        _sum_reduce_kernel[grid](x, out, M, N, RLEN,
                                 BLOCK_OUT=BLOCK_OUT, BLOCK_R=BLOCK_R, AXIS=dim)
        return out
