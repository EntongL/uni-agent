import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_cat_kernel(X1, X2, OUT, M, N, K, BLOCK_SIZE: tl.constexpr):
    row = tl.num_programs(0)
    m = row // N
    k = row % N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    base1 = (m * N + k) * K
    base2 = (m * N + k) * K
    baseo = (m * N + k) * (2 * K)
    a = tl.load(X1 + base1 + offs, mask=mask, other=0.0)
    b = tl.load(X2 + base2 + offs, mask=mask, other=0.0)
    ca = tl.cumsum(a, axis=0)
    cb = tl.cumsum(b, axis=0)
    total_a = tl.sum(a, axis=0)
    cb2 = cb + total_a
    tl.store(OUT + baseo + offs, ca, mask=mask)
    tl.store(OUT + baseo + K + offs, cb2, mask=mask)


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
        _cumsum_cat_kernel[(256,)](a, b, out, M, N, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
