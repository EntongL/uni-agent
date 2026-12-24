import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(x_ptr, out_ptr, N, K, BLOCK_K: tl.constexpr):
    # x is viewed as 2D [M, N, K] where K = prod of all trailing dims.
    # min over the N axis -> [M, K]
    row = tl.program_id(0)
    base = x_ptr + row * N * K
    m = tl.full([BLOCK_K], float('inf'), dtype=tl.float32)
    for n in range(0, N):
        k_off = tl.arange(0, BLOCK_K)
        mask = k_off < K
        vals = tl.load(base + n * K + k_off, mask=mask, other=float('inf'))
        m = tl.minimum(m, vals)
    k_off = tl.arange(0, BLOCK_K)
    mask = k_off < K
    result = m * m
    tl.store(out_ptr + row * K + k_off, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        M = shape[0]
        N = shape[1]
        K = 1
        for s in shape[2:]:
            K *= s
        out_flat = torch.empty((M, K), device=x.device, dtype=x.dtype)
        BLOCK_K = triton.next_power_of_2(K)
        _min_mul_kernel[(M,)](x, out_flat, N, K, BLOCK_K=BLOCK_K)
        out_shape = (shape[0],) + tuple(shape[2:])
        return out_flat.reshape(out_shape)
