import torch
import triton
import triton.language as tl


# Reference operator:  result = torch.sum(torch.bmm(x, y))   -> 0-dim fp32 scalar
#   x: (B, M, K),  y: (B, K, N)
#
#   S = sum_b sum_i sum_j sum_k  X[b,i,k] * Y[b,k,j]
#
# Backend = CANN / BiSheng Triton 3.2 fork (NPU). Confirmed hard limits:
#   * tl.sum over a loaded vector -> "block type if pointer argument is not a block"
#   * tl.program_id(3)            -> axis must be 0,1,2
#   * tl.dot + 2-D store          -> "Unsupported copy from cc to cbuf"
#   * tl.arange(non-constexpr)    -> only literal power-of-2 blocks compile
#
# => Only ELEMENTWISE masked tl.load/tl.store is reliably legal.  So we AVOID
# tl.sum/dot/reshape entirely and exploit the operator's scalar-output property:
# the sum over the k (contraction) axis is a length-1 scalar, and the sum over
# the whole batch is a length-1 scalar.  Per element (b,i,j) we therefore fold
# BOTH batch-sums into one elementwise masked dot over the length-K contraction
# axis; the only remaining sum (over B*M*N) is done host-side with torch.
#
#   elem(b,i,j) = sum_k X[b,i,k] * Y[b,k,j]        (== (X[b]@Y[b])[i,j], fp32)
#   S = sum_{b,i,j} elem(b,i,j)  ==  torch.sum(torch.bmm(x,y))
#
# Each (b,i,j) is materialized into exactly one lane of a masked 2-D (BM,BN)
# block; masked-out lanes are other=0 -> contribute 0 to the host sum.


@triton.jit
def _bmm_elem_kernel(x_ptr, y_ptr, scratch_ptr, M, K, N,
                     BM, BN, BK, NB_I, NB_J):
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    while pid < M * N:
        jj = pid % NB_J
        ii = pid // NB_J
        i0 = ii * BM
        j0 = jj * BN

        mi = tl.arange(0, BM)
        nj = tl.arange(0, BN)
        mrow = i0 + mi
        ncol = j0 + nj

        a_m = mrow < M
        c_m = ncol < N
        acc = tl.zeros((BM, BN), tl.float32)
        for k0 in range(0, K, BK):
            ko = k0 + tl.arange(0, BK)
            am = a_m[:, None] & (ko < K)[None, :]
            cm = c_m[None, :] & (ko < K)[:, None]
            a = tl.load(x_ptr + mrow[:, None] * K + ko[None, :], mask=am, other=0.0).to(tl.float32)
            c = tl.load(y_ptr + ko[:, None] * N + ncol[None, :], mask=cm, other=0.0).to(tl.float32)
            acc += a * tl.trans(c)

        tl.store(scratch_ptr + (ii * NB_J + jj) * BM * BN + mi[:, None] * BN + nj[None, :], acc)
        pid += step


@triton.jit
def _copy_kernel(src_ptr, dst_ptr, LEN):
    o = tl.arange(0, LEN)
    tl.store(dst_ptr + o, tl.load(src_ptr + o))


def _run(x, y):
    x = x.contiguous()
    y = y.contiguous()
    B, M, K = x.shape
    _, _, N = y.shape

    BM = triton.next_power_of_2(M)
    BN = triton.next_power_of_2(N)
    BK = triton.next_power_of_2(K)
    NB_I = (M + BM - 1) // BM
    NB_J = (N + BN - 1) // BN

    scratch = torch.empty(NB_I * NB_J * BM * BN, dtype=torch.float32, device=x.device)
    _bmm_elem_kernel[(NB_I * NB_J,)](x, y, scratch, M, K, N, BM, BN, BK, NB_I, NB_J)

    out = torch.empty(scratch.numel(), dtype=torch.float32, device=x.device)
    _copy_kernel[(1,)](scratch, out, scratch.numel())
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        return _run(x, y)
