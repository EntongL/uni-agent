import torch
import triton
import triton.language as tl


# Reference operator (kept in Triton; forward is NOT pure torch):
#   result = torch.bmm(x, y)   # x:(B,M,K), y:(B,K,N)  -> (B,M,N)
#   result = torch.sum(result) # scalar (0-dim) float32 tensor
#
# Mathematically, the scalar is the sum over every element of the bmm result:
#   S = sum_b sum_i sum_j sum_k  X[b,i,k] * Y[b,k,j]
#
# Each output element (b,i,j) is a length-K dot over k. We map every element to
# one scalar accumulator (no atomics, no cross-program shared index) using a
# 1D element grid of size B*M*N, loop tiles with tl.num_programs(0), and reduce
# the per-element partials host-side in fp32 -> exact float32 scalar.
# All loads are masked 1D loads (valid for any M,N,K,B, incl. K < BLOCK_K).


@triton.jit
def _bmm_sum_kernel(
    x_ptr, y_ptr, scratch_ptr,
    B, M, K, N,
    BLOCK_K: tl.constexpr,
):
    p = tl.program_id(0)
    step = tl.num_programs(0)

    while p < B * M * N:
        b = p // (M * N)
        e = p % (M * N)
        i = e // N
        j = e % N

        xbase = x_ptr + (b * M + i) * K
        ybase = y_ptr + (b * K) * N + j

        acc = tl.zeros((1,), tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            am = offs < K
            a = tl.load(xbase + offs, mask=am, other=0.0).to(tl.float32)
            c = tl.load(ybase + offs * N, mask=am, other=0.0).to(tl.float32)
            acc += tl.sum(a * c)

        tl.store(scratch_ptr + p, acc)
        p += step


def _run(x, y):
    x = x.contiguous()
    y = y.contiguous()
    B, M, K = x.shape
    B2, K2, N = y.shape

    BLOCK_K = 32
    total = B * M * N
    scratch = torch.empty(total, dtype=torch.float32, device=x.device)

    _bmm_sum_kernel[(total,)](x, y, scratch, B, M, K, N, BLOCK_K=BLOCK_K)

    # exact float32 reduction, matches torch.sum(torch.bmm(...)) dtype
    return torch.sum(scratch, dtype=torch.float32)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        return _run(x, y)
