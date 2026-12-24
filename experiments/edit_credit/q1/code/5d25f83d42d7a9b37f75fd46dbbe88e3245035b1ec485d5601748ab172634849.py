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
    # Bitonic merge network implemented in-register as a (16, 32) tile so that
    # each partner value is gathered by a tl.sum/where register shuffle (the
    # partner index lives in [0,32) for every stage, so no cross-lane dataflow
    # beyond the 32-lane sub-block is ever needed).
    #
    #   x : (16, 32)  ->  x[row i, col j] = value at linear index idx = i*32 + j
    #   For stage L (2,4,...,512) and substage k (bit index), the comparator
    #   pairs idx with idx ^ L.  partner = idx ^ L; for the d-direction pair
    #   keep min at the low index and max at the high index.
    #   tl.where(a < b, a, b) is stable for equal keys (low keeps earlier).
    row = tl.program_id(0)
    base = row * N
    i = tl.arange(0, 16)
    j = tl.arange(0, 32)
    x = tl.load(y_ptr + base + i[:, None] * 32 + j[None, :])  # (16, 32)
    idx = i[:, None] * 32 + j[None, :]                        # (16, 32) linear index

    for L in tl.static_range(2, 512, 2):
        # number of leading zero bits of L (bitonic block length); plain int.
        if L == 2:
            n = 1
        elif L == 4:
            n = 2
        elif L == 8:
            n = 3
        elif L == 16:
            n = 4
        elif L == 32:
            n = 5
        elif L == 64:
            n = 6
        elif L == 128:
            n = 7
        else:
            n = 8
        partner_idx = idx ^ L                      # (16, 32), constant for this L
        for k in range(n - 1, -1, -1):
            # gather partner value from the (16,32) register tile:
            #   partner[r, c] = x[r2, c2] where partner_idx[r2, c2] == idx[r, c]
            partner = tl.sum(
                tl.where(partner_idx[None, :, :] == idx[:, None, :],
                         x[None, :, :], 0), 2)         # (16, 32)
            d = (idx >> k) & 1                          # (16, 32) direction bit
            a = tl.where(d == 1, x, partner)
            b = tl.where(d == 1, partner, x)
            x = tl.where(a < b, a, b)

    tl.store(out_ptr + base + i[:, None] * 32 + j[None, :], x)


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
