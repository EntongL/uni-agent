import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    B, M, N, K,
    BN: tl.constexpr, BK: tl.constexpr,
):
    # one program per (row, out-feature tile). K-loop GEMM -> bias -> tanh.
    row = tl.program_id(0)
    oc = tl.program_id(1)
    offs_n = oc * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    x_ptrs = x_ptr + row * K + offs_k
    w_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]  # (BK, BN)
    acc = tl.zeros((BN,), dtype=x_ptr.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)            # (BK,)
        bmat = tl.load(w_ptrs)         # (BK, BN)
        acc += tl.sum(a[:, None] * bmat, 0)
        x_ptrs += BK
        w_ptrs += BK
    bias = tl.load(b_ptr + offs_n)
    z = acc + bias
    # tanh(z) = 1 - 2/(exp(2z)+1), numerically stable for z in [-20, 20]
    e = tl.exp(2.0 * z)
    y = 1.0 - 2.0 / (e + 1.0)
    tl.store(y_ptr + row * N + offs_n, y)


@triton.jit
def _sort_rows_kernel(
    y_ptr, out_ptr,
    N,
    BN: tl.constexpr, NS: tl.constexpr,
):
    # sort one full row (BN elements) ascending using merge-insertion.
    # view the row as (NS, BN//NS) with the last axis contiguous (sorted).
    row = tl.program_id(0)
    base = row * N
    inner = BN // NS
    i = tl.arange(0, NS)
    j = tl.arange(0, inner)
    A = tl.load(y_ptr + base + i[:, None] * inner + j[None, :])  # (NS, inner)

    # merge-insert each block b=1..NS-1 into the already-sorted (b*inner) prefix.
    for b in tl.static_range(1, NS):
        newblock = tl.sum(tl.where(i[:, None] == b, A, 0), 0)  # (inner,)

        # rank of each new element among the sorted prefix
        prefix = tl.sum(tl.where(i[:, None] < b, A, 0), 0)     # (b*inner,)
        less = tl.sum(tl.where(newblock[None, :] >= prefix[:, None], 1, 0), 1)  # (inner,)

        # scatter new elements into their stable positions (rank is unique)
        pos = tl.arange(0, BN)
        A = tl.where(
            (pos[None, :] >= less[:, None]) & (pos[None, :] < less[:, None] + 1),
            newblock[:, None],
            A,
        )
    tl.store(out_ptr + base + tl.arange(0, BN), A)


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
        BN, BK = 64, 32
        grid = (B, triton.cdiv(N, BN))
        _linear_tanh_kernel[grid](x, w, b, y, B, K, N, K, BN=BN, BK=BK)

        out = torch.empty_like(y)
        NS = 16
        _sort_rows_kernel[(B,)](y, out, N, BN=N, NS=NS)
        return out
