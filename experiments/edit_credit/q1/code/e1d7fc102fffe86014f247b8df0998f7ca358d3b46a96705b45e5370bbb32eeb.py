import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_l(
    x_ptr,
    idx_ptr,
    out_ptr,
    D1, K, L,
    J,
    N, NKJ, NJKJ,
    SCALE,
    BLOCK_L: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    offs_l = tl.arange(0, BLOCK_L)
    l_mask = offs_l < L

    for t in tl.range(pid, N * K * J, npg):
        n = t // (K * J)
        rem = t % (K * J)
        k = rem // J
        j = rem % J

        idx_base = (n * J + j) * (K * L) + k * L
        idx = tl.load(idx_ptr + idx_base + offs_l, mask=l_mask, other=0)

        src = n * D1 * K * L + idx * K * L + k * L + offs_l
        x = tl.load(x_ptr + src, mask=l_mask, other=0.0)

        out = x * SCALE + 0.0

        dst = n * NJKJ + j * (K * L) + k * L + offs_l
        tl.store(out_ptr + dst, out, mask=l_mask)


@triton.jit
def _mul_gather_2d(
    x_ptr,
    idx_ptr,
    out_ptr,
    D1, K, L,
    J,
    N, NK, NJKL, NJK,
    SCALE,
    BLOCK_J: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    offs_j = tl.arange(0, BLOCK_J)
    offs_l = tl.arange(0, BLOCK_L)
    offs_jl = offs_j[:, None] * L + offs_l[None, :]
    mask = (offs_j[:, None] < J) & (offs_l[None, :] < L)

    for t in tl.range(pid, N * K, npg):
        n = t // K
        k = t % K

        idx_off = (n * NJKL + k * L) + offs_jl
        idx = tl.load(idx_ptr + idx_off, mask=mask, other=0)

        src = n * D1 * K * L + k * L + offs_l[None, :] + idx * K * L
        x = tl.load(x_ptr + src, mask=mask, other=0.0)

        out = x * SCALE + 0.0

        dst = n * NJKL + k * L + offs_jl
        tl.store(out_ptr + dst, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, gather_dim, index_shape):
        super().__init__()
        self.input_shape = input_shape
        self.gather_dim = gather_dim
        self.index_shape = index_shape

    def forward(self, x, indices):
        assert self.gather_dim == 1, "kernel supports gather_dim == 1"
        N, D1, K, L = x.shape
        J = indices.shape[1]
        out = torch.empty(indices.shape, dtype=x.dtype, device=x.device)

        BLOCK_L = triton.next_power_of_2(L)
        BLOCK_J = triton.next_power_of_2(J)
        grid = (256,)

        if J * L >= 256 and N * K >= 64:
            _mul_gather_2d[grid](
                x, indices, out,
                D1, K, L,
                J,
                N, N * K, J * K * L, N * K,
                2.0,
                BLOCK_J=BLOCK_J,
                BLOCK_L=BLOCK_L,
            )
        else:
            _mul_gather_l[grid](
                x, indices, out,
                D1, K, L,
                J,
                N, N * K * J, J * K * L,
                2.0,
                BLOCK_L=BLOCK_L,
            )
        return out
