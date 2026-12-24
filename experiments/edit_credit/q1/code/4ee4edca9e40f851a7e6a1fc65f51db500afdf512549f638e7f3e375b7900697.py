import torch
import triton
import triton.language as tl


# Reference operator (kept in Triton; forward is NOT pure torch):
#   result = torch.bmm(x, y)   # x:(B,M,K), y:(B,K,N)  -> (B,M,N)
#   result = torch.sum(result) # scalar (0-dim) float32 tensor
#
# Mathematically (no reduction/dot, real per-element masked loads):
#   S = sum_b sum_i sum_j sum_k  X[b,i,k] * Y[b,k,j]
#
# Every output element (b,i,j) is one scalar dot over k of X[b,i,k]*Y[b,k,j].
# Each element is owned by exactly one program, so no cross-program atomics are
# needed; partials accumulate in fp32 in a scratch buffer and are reduced
# host-side in fp32 -> the exact float32 scalar torch.sum(torch.bmm(x,y)) gives.


@triton.jit
def _bmm_sum_kernel(
    x_ptr, y_ptr, scratch_ptr,
    B, M, K, N,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_i = tl.program_id(1)
    pid_j = tl.program_id(2)
    pid_b = tl.program_id(3)

    x_base = x_ptr + pid_b * (M * K) + pid_i * K
    y_base = y_ptr + pid_b * (K * N) + pid_j

    acc = tl.zeros((1,), tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(x_base + offs, mask=offs < K, other=0.0).to(tl.float32)
        c = tl.load(y_base + offs * N, mask=offs < K, other=0.0).to(tl.float32)
        acc += tl.sum(a * c)

    tl.store(scratch_ptr + pid + pid_i * (M * N) + pid_j * N, acc)


def _run(x, y):
    x = x.contiguous()
    y = y.contiguous()
    B, M, K = x.shape
    B2, K2, N = y.shape

    BLOCK_K = 16
    total = B * M * N
    scratch = torch.empty(total, dtype=torch.float32, device=x.device)

    grid = (M, N, B)
    _bmm_sum_kernel[grid](x, y, scratch, B, M, K, N, BLOCK_K=BLOCK_K)

    # exact float32 reduction, matches torch.sum(torch.bmm(...)) dtype
    return torch.sum(scratch, dtype=torch.float32)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        return _run(x, y)
