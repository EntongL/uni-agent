import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_relu_kernel(X_ptr, RANK_ptr, OUT_ptr,
                         N: tl.constexpr,
                         relu_threshold,
                         BI: tl.constexpr,
                         BK: tl.constexpr,
                         BJ: tl.constexpr):
    """
    For each row of length N, compute argsort (stable, ascending) then relu(idx - threshold).
    One program per row. Uses RANK_ptr as scratch for rank values.
    """
    row = tl.program_id(0)
    x_base = X_ptr + row * N
    rank_base = RANK_ptr + row * N

    # Phase 1: Compute rank[i] for all i using tiled 2D comparisons
    # rank[i] = #{k : x[k] < x[i]} + #{k : x[k] == x[i] and k < i}
    for i0 in range(0, N, BI):
        offs_i = i0 + tl.arange(0, BI)  # (BI,)
        x_i = tl.load(x_base + offs_i)   # (BI,)
        ii = tl.reshape(offs_i, (BI, 1))  # (BI, 1)
        xi = tl.reshape(x_i, (BI, 1))     # (BI, 1)

        rank_acc = tl.zeros((BI,), dtype=tl.int32)
        for k0 in range(0, N, BK):
            offs_k = k0 + tl.arange(0, BK)  # (BK,)
            x_k = tl.load(x_base + offs_k)   # (BK,)
            xk = tl.reshape(x_k, (1, BK))     # (1, BK)
            ki = tl.reshape(offs_k, (1, BK))  # (1, BK)

            lt = (xk < xi).to(tl.int32)       # (BI, BK)
            eq = (xk == xi).to(tl.int32)      # (BI, BK)
            klti = (ki < ii).to(tl.int32)     # (BI, BK)
            contrib = lt + eq * klti          # (BI, BK)
            rank_acc += tl.sum(contrib, axis=1)  # (BI,)

        # Store rank for this i-tile
        tl.store(rank_base + offs_i, rank_acc)

    # Phase 2: For each output position j, find i where rank[i] == j, apply relu
    for j0 in range(0, N, BJ):
        offs_j = j0 + tl.arange(0, BJ)  # (BJ,)
        jj = tl.reshape(offs_j, (1, BJ))  # (1, BJ)

        # result[j] = sum_i (float(i) * (rank[i] == j))
        # Tile over i in blocks of BI
        res_acc = tl.zeros((BJ,), dtype=tl.float32)
        for i0 in range(0, N, BI):
            offs_i2 = i0 + tl.arange(0, BI)  # (BI,)
            rk = tl.load(rank_base + offs_i2)  # (BI,)
            rk2 = tl.reshape(rk, (BI, 1))       # (BI, 1)
            match = (rk2 == jj).to(tl.float32)  # (BI, BJ)
            ifl = tl.reshape(offs_i2.to(tl.float32), (BI, 1))  # (BI, 1)
            res_acc += tl.sum(ifl * match, axis=0)  # (BJ,)

        out_val = tl.maximum(res_acc - relu_threshold, 0.0)
        tl.store(OUT_ptr + row * N + offs_j, out_val)


class ModelNew(nn.Module):
    def __init__(self, input_size, relu_threshold):
        super().__init__()
        self.input_size = input_size
        self.relu_threshold = relu_threshold

    def forward(self, x):
        batch_size, N = x.shape
        out = torch.empty((batch_size, N), dtype=torch.float32, device=x.device)
        rank_buf = torch.empty((batch_size, N), dtype=torch.int32, device=x.device)
        BI = 32
        BK = 32
        BJ = 32
        _argsort_relu_kernel[(batch_size,)](
            x, rank_buf, out, N, self.relu_threshold,
            BI=BI, BK=BK, BJ=BJ,
        )
        return out
