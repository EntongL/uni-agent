import torch
import triton
import triton.language as tl


@triton.jit
def _row_cumsum(A, OUT, M, N, K, KOFF, BLOCK_SIZE: tl.constexpr):
    mrow = tl.program_id(0)
    if mrow < (M * N):
        m = mrow // N
        k = mrow % N
        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < K
        base = (m * N + k) * K
        x = tl.load(A + base + offs, mask=mask, other=0.0)
        c = tl.cumsum(x, axis=0)
        tl.store(OUT + base + KOFF + offs, c, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_features, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, input1, input2):
        a = input1
        b = input2
        M, N, K = a.shape
        out = torch.empty((M, N, 2 * K), device=a.device, dtype=a.dtype)
        BLOCK_SIZE = triton.next_power_of_2(K)
        grid = (256,)
        _row_cumsum[grid](a, out, M, N, K, 0, BLOCK_SIZE=BLOCK_SIZE)
        _row_cumsum[grid](b, out, M, N, K, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
