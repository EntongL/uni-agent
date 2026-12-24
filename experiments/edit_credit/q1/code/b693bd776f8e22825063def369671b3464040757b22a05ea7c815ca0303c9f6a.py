import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_dim1_kernel(
    x_ptr, out_ptr,
    B, N, H, W, K,
    BLOCK_SIZE: tl.constexpr,
):
    """argsort along dim=1 (size K) for a (B, N, H, W) tensor.

    For each (b, h, w) position, compute the ascending-rank index for each
    of the K values x[b, k, h, w].  Output layout is (B, N, H, W); after
    nn.Flatten() the tensor is returned contiguously.
    """
    pid = tl.program_id(0)
    HW = H * W
    h = pid // W
    w = pid % W

    # contiguous row base offset for x[b, k, h, w] = b*N*H*W + k*H*W + (h*W + w)
    base = h * W + w
    # vector of K elements across k for all b
    k = tl.arange(0, K)
    b = tl.arange(0, BLOCK_SIZE)

    mask_b = b < B
    # shape (BLOCK_SIZE, K): value[b, k] = x[b, k, h, w]
    vals = tl.load(x_ptr + (b[:, None] * (N * HW) + k[None, :] * HW + base[None, :]),
                   mask=mask_b[:, None], other=0.0)

    # argsort ascending: rank index for each k = count of (j<k) strictly less
    # plus (j==k).  Use tie-break by index for stable argsort semantics.
    # For each pair (b, k, j): contribution to rank[k] from j:
    #   j contributes 1 if x[b,j] < x[b,k]  OR  (x[b,j] == x[b,k] AND j < k)
    rank = tl.zeros((BLOCK_SIZE, K), dtype=tl.int32)
    j = tl.arange(0, K)
    # (BLOCK_SIZE, K(k), K(j))
    v_k = vals[:, k[None, None], None]
    v_j = vals[:, None, j[None, None]]
    less = v_j < v_k
    equal = (v_j == v_k) & (j[None, None, :] < k[None, :, None])
    contrib = less | equal
    rank = tl.sum(contrib.to(tl.int32), axis=2)

    tl.store(out_ptr + b[:, None] * (N * HW) + k[None, :] * HW + base[None, :],
             rank, mask=mask_b[:, None])


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        B, N, H, W = x.shape
        K = N
        out = torch.empty((B, N, H, W), device=x.device, dtype=torch.int64)
        HW = H * W
        BLOCK_SIZE = max(1, triton.next_power_of_2(B))
        _argsort_dim1_kernel[(HW,)](
            x, out, B, N, H, W, K, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.reshape(-1)
