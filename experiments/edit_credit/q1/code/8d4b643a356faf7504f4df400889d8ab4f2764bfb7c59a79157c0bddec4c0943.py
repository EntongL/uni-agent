import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    base = x_ptr + row * N
    v = tl.load(base + offs, mask=offs < N, other=0.0)
    vm = tl.where(offs < N, v, 0.0)

    # Order-statistic median using only 1D tl.sum and small (N x N) accumulators.
    # No tl.sort, no tl.tanh, no inf.
    # rank[i] = #{j : v[j] < v[i]} + #{j : v[j] == v[i] and j < i}   (in [0, N))
    less = tl.sum(tl.where(vm[:, None] < vm[None, :], 1.0, 0.0), axis=1)
    tie_before = tl.sum(tl.where((vm[:, None] == vm[None, :]) & (offs[None, :] < offs[:, None]), 1.0, 0.0), axis=1)
    rank = less + tie_before

    # sorted value at position p = sum_i v[i] * [ rank[i] == p ];  even N -> p = N/2.
    med = tl.sum(v * (rank == (N // 2)).to(v.dtype))

    # tanh(med) = 1 - 2 / (exp(2*med) + 1)
    e = tl.exp(2.0 * med)
    res = 1.0 - 2.0 / (e + 1.0)
    tl.store(out_ptr + row, res)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[1]
        B = x.shape[0]
        out = torch.empty((B,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _median_tanh_kernel[(B,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
