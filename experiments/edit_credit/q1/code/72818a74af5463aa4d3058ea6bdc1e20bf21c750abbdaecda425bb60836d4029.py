import torch
import triton
import triton.language as tl


@triton.jit
def _prod_floor_kernel(x_ptr, out_ptr, N, M, BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    row = tl.program_id(0)
    m_off = tl.arange(0, BLOCK_M)
    m_mask = m_off < M
    acc = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    for n in range(0, N):
        vals = tl.load(x_ptr + row * N * M + n * M + m_off, mask=m_mask, other=1.0)
        acc = acc * vals
    result = tl.floor(acc)
    tl.store(out_ptr + row * M + m_off, result, mask=m_mask)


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
        BLOCK_M = 128
        grid = (shape[0],)
        _prod_floor_kernel[grid](x, out, N, M, BLOCK_N=1, BLOCK_M=BLOCK_M)
        return out.reshape(shape[0], *shape[2:])
