import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(x_ptr, out_ptr, N, K, L, sx_k, sx_l, so_k, so_l, BLOCK_KL: tl.constexpr):
    # x: [M, N, K, L]; out: [M, K, L]
    # Each program handles one m (row along dim 0).
    m = tl.program_id(0)
    base_x = x_ptr + m * N * K * L
    base_o = out_ptr + m * K * L
    kl = tl.arange(0, BLOCK_KL)
    kmask = kl < K * L
    kk = kl // L
    ll = kl % L
    oidx = kk * so_k + ll * so_l
    xidx = kk * sx_k + ll * sx_l
    # init with first n slice
    mvals = tl.load(base_x + xidx, mask=kmask, other=float('inf'))
    for n in range(1, N):
        vals = tl.load(base_x + n * K * L + xidx, mask=kmask, other=float('inf'))
        mvals = tl.minimum(mvals, vals)
    result = mvals * mvals
    tl.store(base_o + oidx, result, mask=kmask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N, K, L = x.shape
        out = torch.empty((M, K, L), device=x.device, dtype=x.dtype)
        BLOCK_KL = triton.next_power_of_2(K * L)
        _min_mul_kernel[(M,)](
            x, out, N, K, L,
            L, 1, L, 1,
            BLOCK_KL=BLOCK_KL,
        )
        return out
