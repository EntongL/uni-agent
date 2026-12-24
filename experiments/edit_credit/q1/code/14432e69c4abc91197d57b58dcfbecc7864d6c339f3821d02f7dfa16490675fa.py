import torch
import triton
import triton.language as tl


@triton.jit
def _prod_floor_kernel(x_ptr, out_ptr, N, M, BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    row = tl.program_id(0)
    acc = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    for n0 in range(0, N, BLOCK_N):
        n_off = n0 + tl.arange(0, BLOCK_N)
        m_off = tl.arange(0, BLOCK_M)
        mask = (n_off < N) & (m_off < M)
        vals = tl.load(x_ptr + row * N * M + n_off[:, None] * M + m_off[None, :],
                       mask=mask, other=1.0)
        acc = tl.math.prod(vals, axis=0) * acc
    result = tl.math.floor(acc)
    tl.store(out_ptr + row * M + tl.arange(0, BLOCK_M), result,
             mask=tl.arange(0, BLOCK_M) < M)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        N = shape[1]
        M = 1
        for d in shape[2:]:
            M *= d
        out = torch.empty((shape[0], M), dtype=x.dtype, device=x.device)
        BLOCK_N = 32
        BLOCK_M = 128
        grid = (shape[0],)
        _prod_floor_kernel[grid](x, out, N, M, BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M)
        return out.reshape(shape[0], *shape[2:])
