import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(x_ptr, out_ptr, M, N, K, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    # load full row [N*K] and reduce min along dim 1
    n = tl.arange(0, BLOCK_N)
    k = tl.arange(0, BLOCK_K)
    mask = (n[:, None] < N) & (k[None, :] < K)
    ptr = x_ptr + row * N * K + n[:, None] * K + k[None, :]
    vals = tl.load(ptr, mask=mask, other=float('inf'))
    m = tl.min(vals)
    tl.store(out_ptr + row, m * m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # input is (M, N, K); min over dim=1 -> result shape (M, K)
        M = shape[0]
        N = shape[1]
        K = shape[2]
        out = torch.empty((M, K), device=x.device, dtype=x.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_K = triton.next_power_of_2(K)
        _min_mul_kernel[(M,)](x, out, M, N, K, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
