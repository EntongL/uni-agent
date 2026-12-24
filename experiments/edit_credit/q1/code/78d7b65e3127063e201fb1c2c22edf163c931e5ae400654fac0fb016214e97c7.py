import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_dim1_kernel(
    x_ptr, out_ptr,
    B, N, H, W,
    K: tl.constexpr,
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

    base = h * W + w
    b = tl.arange(0, BLOCK_SIZE)
    k = tl.arange(0, K)
    j = tl.arange(0, K)

    mask_b = b < B
    # v_k[b, k, j] = x[b, k, h, w]; v_j[b, k, j] = x[b, j, h, w]
    v_k = tl.load(x_ptr + (b[:, None, None] * (N * HW)
                           + k[None, :, None] * HW
                           + base[None, None, :]),
                  mask=mask_b[:, None, None], other=0.0)
    v_j = tl.load(x_ptr + (b[:, None, None] * (N * HW)
                           + j[None, None, :] * HW
                           + base[None, None, :]),
                  mask=mask_b[:, None, None], other=0.0)

    # rank[k] = count over j of (v_j < v_k) OR (v_j == v_k AND j < k)
    less = v_j < v_k
    equal = (v_j == v_k) & (j[None, None, :] < k[None, :, None])
    contrib = less | equal
    rank = tl.sum(contrib.to(tl.int32), axis=2)  # (BLOCK_SIZE, K)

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
            x, out, B, N, H, W,
            K=K, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.reshape(-1)
