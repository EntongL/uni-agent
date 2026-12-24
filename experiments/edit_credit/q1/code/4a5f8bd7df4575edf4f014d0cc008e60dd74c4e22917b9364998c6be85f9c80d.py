import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(
    x_ptr,
    idx_ptr,
    out_ptr,
    D0, D1, D2, D3,
    J, K, L,
    N, T,
    SCALE,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    # per-program scalar gather over the last two dims (k, l)
    offs = tl.arange(0, BLOCK_SIZE)
    kl = offs % L
    k = offs // L

    for t in tl.range(pid, T, npg):
        j = t % J
        rem = t // J
        n = rem // (K * L)
        m = rem % (K * L)

        # gather index (scalar): x[n, idx[n, j, k, l], k, l]
        idx = tl.load(idx_ptr + (n * J + j) * K * L + m)

        # load value is scalar (scalar gather idx) -> scalar pointer
        src = n * D1 * D2 * D3 + idx * D2 * D3 + k * L + kl
        x = tl.load(x_ptr + src)

        # scaling (scalar)
        out = x * SCALE + 0.0

        # store pointer is a block -> matches block value (scalar broadcast)
        dst = n * J * K * L + j * K * L + m + offs
        tl.store(out_ptr + dst, out)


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

        T = N * J * K * L
        BLOCK_SIZE = triton.next_power_of_2(K * L)
        grid = (256,)
        _mul_gather_kernel[grid](
            x, indices, out,
            N, D1, K, L,
            J, K, L,
            N, T,
            2.0,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
