import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    N, K,
    BN: tl.constexpr, BK: tl.constexpr,
):
    # one program per (row, out-feature tile). K-loop GEMM -> bias -> tanh.
    row = tl.program_id(0)
    oc = tl.program_id(1)
    offs_n = oc * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    x_ptrs = x_ptr + row * K + offs_k
    # W is (N, K) row-major; weight[n, k] is at n*K + k.
    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]  # (BN, BK)
    acc = tl.zeros((BN,), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)            # (BK,)
        bmat = tl.load(w_ptrs)         # (BN, BK)
        acc += tl.sum(a[None, :] * bmat, 1)
        x_ptrs += BK
        w_ptrs += BK
    bias = tl.load(b_ptr + offs_n)
    z = acc + bias
    z = z.to(y_ptr.dtype.element_ty)
    # tanh(z) = 1 - 2/(exp(2z)+1), numerically stable for z in [-20, 20]
    e = tl.exp(2.0 * z)
    y = 1.0 - 2.0 / (e + 1.0)
    tl.store(y_ptr + row * N + offs_n, y)


@triton.jit
def _sort_rows_kernel(
    y_ptr, out_ptr,
    N: tl.constexpr,
):
    # Stable ascending sort of one row of N floats (N = 512, a power of two).
    # Bitonic merge network run in-register on a flat (N,) vector.  Each
    # comparator gathers its partner value from the current register tile with
    # a one-hot tl.sum/where (the (N,N) one-hot reduces to a single gather).
    # For stage L and substage k the partner of idx is idx ^ L; for the
    # d-direction pair keep min at the low index and max at the high index.
    #   tl.where(a < b, a, b) is stable for equal keys (low keeps earlier).
    row = tl.program_id(0)
    base = row * N
    idx = tl.arange(0, N)
    x = tl.load(y_ptr + base + idx)

    for L in tl.static_range(2, 512, 2):
        n = L.bit_length() - 1  # number of leading zero bits of L
        pidx = idx ^ L          # (N,) partner index, constant for this L
        for k in tl.static_range(n - 1, -1, -1):
            partner = tl.sum(
                tl.where(pidx[None, :] == idx[:, None], x[None, :], 0), 1)  # (N,)
            d = (idx >> k) & 1
            a = tl.where(d == 1, x, partner)
            b = tl.where(d == 1, partner, x)
            x = tl.where(a < b, a, b)

    tl.store(out_ptr + base + idx, x)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        B, K = x.shape
        N = self.linear.weight.shape[0]

        w = self.linear.weight
        b = self.linear.bias

        y = torch.empty((B, N), dtype=x.dtype, device=x.device)
        BN, BK = 32, 32
        grid = (B, triton.cdiv(N, BN))
        _linear_tanh_kernel[grid](x, w, b, y, N, K, BN=BN, BK=BK)

        out = torch.empty_like(y)
        _sort_rows_kernel[(B,)](y, out, N=N)
        return out
