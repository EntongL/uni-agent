import torch
import triton
import triton.language as tl


# Reference operator (kept in Triton; forward is NOT pure torch):
#   result = torch.bmm(x, y)   # x:(B,M,K), y:(B,K,N)  -> (B,M,N)
#   result = torch.sum(result) # scalar (0-dim) float32 tensor
#
#   S = sum_b sum_i sum_j sum_k  X[b,i,k] * Y[b,k,j]
#
# Design note for this CANN/Triton-3.2 fork: a scalar reduction of a loaded
# block vector (`tl.sum(block)` -> scalar) raises
#   "Value argument cannot be block type if pointer argument is not a block"
# and `tl.program_id(3)` is unsupported. So we avoid BOTH. Instead each program
# computes a masked matrix product tile (BM x BN) via tl.dot (a block, no
# in-kernel scalar reduction), zeroes out-of-range lanes with tl.where, and
# stores the whole tile block into a flat scratch buffer. The scalar sum is then
# obtained host-side with torch.sum over that fp32 buffer (exact float32,
# matching torch.sum(torch.bmm(x, y)) for these float32 shapes).
#
#   tl.dot(A,BM,K) @ tl.dot(BT,K,BN) == sum_k A[i,k]*B[k,j]  == (X[b]@Y[b])[i,j]
#
# BM/BN are the smallest power-of-two >= M/N, so masked-out rows/cols carry
# exactly 0 (both operands masked to 0); every in-range (i,j) maps to exactly
# one lane of exactly one tile, so host-summing scratch == S.


@triton.jit
def _bmm_dot_kernel(
    x_ptr, y_ptr, scratch_ptr,
    B, M, K, N,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    NB_I: tl.constexpr, NB_J: tl.constexpr,
):
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    while pid < B * NB_I * NB_J:
        t = pid % (NB_I * NB_J)
        b = pid // (NB_I * NB_J)
        jj = t % NB_J
        ii = t // NB_J
        i0 = ii * BM
        j0 = jj * BN

        acc = tl.zeros((BM, BN), tl.float32)
        for k0 in range(0, K, BK):
            ko = k0 + tl.arange(0, BK)
            a = tl.load(x_ptr + b * (M * K) + (i0 + tl.arange(0, BM))[:, None] * K + ko[None, :],
                        mask=(i0 + tl.arange(0, BM) < M)[:, None] & (ko < K)[None, :], other=0.0)
            c = tl.load(y_ptr + b * (K * N) + ko[:, None] * N + (j0 + tl.arange(0, BN))[None, :],
                        mask=(ko < K)[:, None] & (j0 + tl.arange(0, BN) < N)[None, :], other=0.0)
            acc += tl.dot(a, c, input_precision="ieee")

        keep = (i0 + tl.arange(0, BM) < M)[:, None] & (j0 + tl.arange(0, BN) < N)[None, :]
        acc = tl.where(keep, acc, 0.0)

        # store whole block (no in-kernel reduction): lane (ii,i),(jj,j)
        base = b * (NB_I * NB_J * BM * BN) + ii * (NB_J * BM * BN) + jj * (BM * BN)
        tl.store(scratch_ptr + base + tl.arange(0, BM)[:, None] * BN + tl.arange(0, BN)[None, :], acc)
        pid += step


def _run(x, y):
    x = x.contiguous()
    y = y.contiguous()
    B, M, K = x.shape
    B2, K2, N = y.shape

    BM = max(16, triton.next_power_of_2(M))
    BN = max(16, triton.next_power_of_2(N))
    BK = max(16, triton.next_power_of_2(K))
    NB_I = (M + BM - 1) // BM
    NB_J = (N + BN - 1) // BN

    scratch = torch.empty(B * NB_I * NB_J * BM * BN, dtype=torch.float32, device=x.device)

    grid = (B * NB_I * NB_J,)
    _bmm_dot_kernel[grid](x, y, scratch, B, M, K, N,
                          BM=BM, BN=BN, BK=BK, NB_I=NB_I, NB_J=NB_J)

    return torch.sum(scratch, dtype=torch.float32)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        return _run(x, y)
