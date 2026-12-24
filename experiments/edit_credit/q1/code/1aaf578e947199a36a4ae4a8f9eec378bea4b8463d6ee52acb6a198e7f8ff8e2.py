import torch
import triton
import triton.language as tl


@triton.jit
def _rank_kernel(
    x_ptr,
    rank_ptr,
    N,
    stride_rm,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N

    base = x_ptr + row * stride_rm
    vals = tl.load(base + offs, mask=mask, other=float("inf"))

    vi = vals[:, None]
    vk = vals[None, :]
    ik = offs[:, None]
    kk = offs[None, :]
    vm = mask[:, None]
    km = mask[None, :]

    # single fused predicate, reduced immediately -> one N x N live
    pred = ((vk < vi) | ((vk == vi) & (kk < ik))) & vm & km
    rank = tl.sum(pred.to(tl.int32), axis=1)  # [i]

    tl.store(rank_ptr + row * N + offs, rank, mask=mask)


@triton.jit
def _scatter_kernel(
    x_ptr,
    rank_ptr,
    out_ptr,
    N,
    stride_rm,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N

    base = x_ptr + row * stride_rm
    vals = tl.load(base + offs, mask=mask, other=0.0)
    rank = tl.load(rank_ptr + row * N + offs, mask=mask, other=0)

    # out[j] = vals[i] where rank_i == j ; exactly one i per j
    hit = (rank[:, None] == offs[None, :]) & mask[None, :] & (offs[None, :] < N)
    out_row = tl.sum(tl.where(hit, vals[:, None], 0.0), axis=0)  # [j]

    tl.store(out_ptr + row * N + offs, out_row, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, weight_shape):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty_like(x)
        rank = torch.empty((M, N), dtype=torch.int32, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _rank_kernel[(M,)](x, rank, N, x.stride(0), BLOCK_N=BLOCK_N)
        _scatter_kernel[(M,)](x, rank, out, N, x.stride(0), BLOCK_N=BLOCK_N)
        return out
