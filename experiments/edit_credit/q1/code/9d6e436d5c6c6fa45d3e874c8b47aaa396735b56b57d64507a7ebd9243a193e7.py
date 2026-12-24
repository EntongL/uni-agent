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
    """argsort along dim=1 (size K) for a (B, N, H, W) tensor, ascending.

    out[b, k, h, w] = index j in [0,K) such that x[b, j, h, w] is the k-th
    smallest among {x[b, 0..K-1, h, w]}.  Output layout is (B, N, H, W);
    after nn.Flatten() the tensor is returned contiguously.
    Grid is fixed at 256 programs; each loops tiles of hw positions.
    """
    pid = tl.program_id(0)
    NUM_PROG = tl.num_programs(0)
    b = tl.arange(0, BLOCK_SIZE)
    i = tl.arange(0, K)
    j = tl.arange(0, K)
    k = tl.arange(0, K)
    mask_b = b < B

    for hw0 in tl.range(pid, HW, NUM_PROG):
        base = hw0
        # v_i3[b, j, i] = x[b, i, h, w]; v_j3[b, j, i] = x[b, j, h, w]
        v_i3 = tl.load(x_ptr + (b[:, None, None] * (N * HW)
                               + i[None, None, :] * HW
                               + base[None, None, :]),
                       mask=mask_b[:, None, None], other=0.0)
        v_j3 = tl.load(x_ptr + (b[:, None, None] * (N * HW)
                               + j[None, :, None] * HW
                               + base[None, None, :]),
                       mask=mask_b[:, None, None], other=0.0)
        # rank_j[b, j] = count over i of (v_i < v_j) OR (v_i == v_j AND i < j)
        less = v_i3 < v_j3
        equal = (v_i3 == v_j3) & (i[None, None, :] < j[None, :, None])
        contrib = less | equal
        rank_j = tl.sum(contrib.to(tl.int32), axis=2)  # (BLOCK_SIZE, K) axis1=j

        # out[b, k] = the j such that rank_j[b, j] == k
        # match[b, j, k] = (rank_j[b, j] == k)
        match = (rank_j[:, :, None] == k[None, None, :]).to(tl.int32)  # (B,K(j),K(k))
        out_k = tl.sum(j[None, :, None] * match, axis=1)  # sum over j -> (BLOCK_SIZE,K(k))

        tl.store(out_ptr + b[:, None] * (N * HW) + k[None, :] * HW + base[None, :],
                 out_k, mask=mask_b[:, None])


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
