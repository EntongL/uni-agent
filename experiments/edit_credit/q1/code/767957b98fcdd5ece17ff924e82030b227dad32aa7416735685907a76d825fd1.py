import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_kernel(X, OUT, M, N, K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    m = row // N
    k = row % N

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    base = (m * N + k) * K

    a = tl.load(X + base + offs, mask=mask, other=0.0)
    ca = tl.cumsum(a, axis=0)
    tl.store(OUT + base + offs, ca, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_features, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, input1, input2):
        M, N, K = input1.shape
        o1 = torch.empty_like(input1)
        o2 = torch.empty_like(input2)
        BLOCK_SIZE = triton.next_power_of_2(K)
        grid = (M * N,)
        _cumsum_kernel[grid](input1, o1, M, N, K, BLOCK_SIZE=BLOCK_SIZE)
        _cumsum_kernel[grid](input2, o2, M, N, K, BLOCK_SIZE=BLOCK_SIZE)
        return [o1, o2]
