import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(x_ptr, out_ptr, N, K, BLOCK_NK: tl.constexpr):
    # x is viewed as 2D [R, N, K] where R = prod of leading dims.
    # min over dim=1 (the N axis) -> [R, K]
    row = tl.program_id(0)
    base = x_ptr + row * N * K
    m = tl.full([BLOCK_NK], float('inf'), dtype=tl.float32)
    for n in range(0, N):
        k_off = tl.arange(0, BLOCK_NK)
        mask = k_off < K
        vals = tl.load(base + n * K + k_off, mask=mask, other=float('inf'))
        m = tl.minimum(m, vals)
    k_off = tl.arange(0, BLOCK_NK)
    mask = k_off < K
    result = m * m
    tl.store(out_ptr + row * K + k_off, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        K = shape[-1]
        N = shape[-2]
        R = 1
        for s in shape[:-2]:
            R *= s
        out = torch.empty((R, K), device=x.device, dtype=x.dtype)
        BLOCK_NK = triton.next_power_of_2(K)
        _min_mul_kernel[(R,)](x, out, N, K, BLOCK_NK=BLOCK_NK)
        return out
