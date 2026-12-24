import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_relu_kernel(X_ptr, OUT_ptr,
                         N: tl.constexpr,
                         relu_threshold,
                         BK: tl.constexpr,
                         BJ: tl.constexpr):
    """
    For each row of length N, compute argsort (stable, ascending) then relu(idx - threshold).
    One program per row.
    """
    row = tl.program_id(0)
    x_base = X_ptr + row * N

    offs_n = tl.arange(0, N)
    # Load full row: shape (N,)
    x_row = tl.load(x_base + offs_n)  # (N,)

    # Compute rank[i] = #{k : x[k] < x[i]} + #{k : x[k] == x[i] and k < i}
    # Tile over k in blocks of BK
    rank = tl.zeros((N,), dtype=tl.int32)

    for k0 in range(0, N, BK):
        offs_k = k0 + tl.arange(0, BK)  # (BK,)
        x_k = tl.load(x_base + offs_k)   # (BK,)
        # Build (N, BK) comparison using reshape for broadcasting
        xi = tl.reshape(x_row, (N, 1))       # (N, 1)
        xk = tl.reshape(x_k, (1, BK))         # (1, BK)
        lt = (xk < xi).to(tl.int32)     # (N, BK)
        eq = (xk == xi).to(tl.int32)    # (N, BK)
        # k < i: offs_k (BK,) vs offs_n (N,)
        ki = tl.reshape(offs_k, (1, BK))      # (1, BK)
        ii = tl.reshape(offs_n, (N, 1))      # (N, 1)
        klti = (ki < ii).to(tl.int32)   # (N, BK)
        contrib = lt + eq * klti        # (N, BK)
        rank += tl.sum(contrib, axis=1)  # (N,)

    # Now rank[i] is the sorted position of element i.
    # argsort_result[j] = i such that rank[i] == j
    # out[j] = relu(float(argsort_result[j]) - relu_threshold)
    # Compute in tiles of j:
    for j0 in range(0, N, BJ):
        offs_j = j0 + tl.arange(0, BJ)  # (BJ,)
        # match[i, j] = (rank[i] == j)  shape (N, BJ)
        rk = tl.reshape(rank, (N, 1))        # (N, 1)
        jj = tl.reshape(offs_j, (1, BJ))      # (1, BJ)
        match = (rk == jj).to(tl.float32)  # (N, BJ)
        # result[j] = sum_i (float(i) * match[i,j])
        ifl = tl.reshape(offs_n.to(tl.float32), (N, 1))  # (N, 1)
        res = tl.sum(ifl * match, axis=0)  # (BJ,)
        out_val = tl.maximum(res - relu_threshold, 0.0)
        tl.store(OUT_ptr + row * N + offs_j, out_val)


class ModelNew(nn.Module):
    def __init__(self, input_size, relu_threshold):
        super().__init__()
        self.input_size = input_size
        self.relu_threshold = relu_threshold

    def forward(self, x):
        batch_size, N = x.shape
        out = torch.empty((batch_size, N), dtype=torch.float32, device=x.device)
        BK = 64
        BJ = 64
        _argsort_relu_kernel[(batch_size,)](
            x, out, N, self.relu_threshold,
            BK=BK, BJ=BJ,
        )
        return out
