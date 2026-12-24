import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                        M, N, K,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """y[m, n] = tanh( sum_k x[m, k] * w[n, k] + b[n] ).

    x is (M, K) row-major, w is the nn.Linear weight (N, K) row-major,
    b is (N,).  out is (M, N).
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(x_ptr + offs_m[:, None] * K + (offs_k + k)[None, :],
                    mask=mask_m[:, None], other=0.0)
        b = tl.load(w_ptr + offs_n[None, :] * K + (offs_k + k)[:, None],
                    mask=mask_n[None, :], other=0.0)
        acc = tl.dot(a, b, acc)

    bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    acc = acc + bias[None, :]
    acc = tl.math.tanh(acc)

    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _sort_bitonic_kernel(x_ptr, out_ptr,
                         N: tl.constexpr, LOGN: tl.constexpr):
    """Ascending sort of N elements (N a power of two) held in one register tile.

    Classical bitonic sort.  For each stage j (group size 2^(j+1)) the array is
    split into groups; inside each group the two halves are merged, reversing
    the odd-indexed halves first so the pair is bitonic.  Every comparison is a
    vectorised where/sum reduction over the whole N-element tile, so all lanes
    see the same values and no cross-lane data movement is needed.
    """
    i = tl.arange(0, N)
    x = tl.load(x_ptr + i)

    for j in tl.static_range(0, LOGN):
        gs = 2 * (1 << j)
        hs = 1 << j
        for k in tl.static_range(0, j + 1):
            # partner index for the comparison of this element i
            partner = (i & ~(gs - 1)) | (((i >> k) & 1) * hs) | (i & (hs - 1))
            xp = tl.sum(tl.where(i == partner, x, 0.0))
            # ascending: keep the smaller in the lower half of the group
            lt = x < xp
            swap = lt & (((i >> k) & 1) == 1)
            x = tl.where(i == partner, tl.where(swap, x, xp), x)
            x = tl.where(swap, xp, x)

    tl.store(out_ptr + i, x)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        M, K = x.shape
        N = self.out_features

        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BM = 32
        BN = 32
        BK = 32
        _linear_tanh_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            x, self.linear.weight, self.linear.bias, out,
            M, N, K, BM=BM, BN=BN, BK=BK)

        # global ascending sort of the whole M*N tensor (matches torch.sort on a 2-D input)
        flat_in = out.reshape(-1)
        flat_out = torch.empty_like(flat_in)
        numel = flat_in.numel()
        logn = 1
        while (1 << logn) < numel:
            logn += 1
        _sort_bitonic_kernel[(1,)](flat_in, flat_out, N=numel, LOGN=logn)
        return flat_out
