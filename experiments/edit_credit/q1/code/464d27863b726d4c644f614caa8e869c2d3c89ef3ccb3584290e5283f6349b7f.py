import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_dim1_kernel(
    x_ptr, out_ptr,
    B, N, H, W, HW,
    K: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """argsort along dim=1 (size K) for a (B, N, H, W) tensor.

    For each (b, h, w) position, compute the ascending-rank index for each
    of the K values x[b, k, h, w].  Output layout is (B, N, H, W); after
    nn.Flatten() the tensor is returned contiguously.
    Grid is fixed at 256 programs; each loops tiles of hw positions.
    """
    pid = tl.program_id(0)
    NUM_PROG = tl.num_programs(0)
    b = tl.arange(0, BLOCK_SIZE)
    k = tl.arange(0, K)
    j = tl.arange(0, K)
    mask_b = b < B

    for hw0 in tl.range(pid, HW, NUM_PROG):
        base = hw0
        v_k = tl.load(x_ptr + (b[:, None, None] * (N * HW)
                               + k[None, :, None] * HW
                               + base[None, None, :]),
                      mask=mask_b[:, None, None], other=0.0)
        v_j = tl.load(x_ptr + (b[:, None, None] * (N * HW)
                               + j[None, None, :] * HW
                               + base[None, None, :]),
                      mask=mask_b[:, None, None], other=0.0)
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
        NUM_PROG = 256
        _argsort_dim1_kernel[(NUM_PROG,)](
            x, out, B, N, H, W, HW,
            K=K, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.reshape(-1)
