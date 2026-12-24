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
    N, NKJ,
    scale,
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

        # indices has shape [N, J, K, L]; element (n, j, k, l) -> D1 coordinate.
        idx_base = (n * J + j) * (K * L) + k * L
        idx = tl.load(idx_ptr + idx_base + offs_l, mask=l_mask, other=0)

        # out[n,j,k,l] = x[n, idx, k, l] * scale
        #   x flat   = n*D1*K*L + idx*K*L + k*L + l
        #   out flat = n*J*K*L  + j*K*L  + k*L + l
        src = n * D1 * K * L + idx * K * L + k * L + offs_l
        x = tl.load(x_ptr + src, mask=l_mask, other=0.0)

        dst = n * NKJ + j * (K * L) + k * L + offs_l
        tl.store(out_ptr + dst, x * scale, mask=l_mask)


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
        grid = (256,)

        _mul_gather_l[grid](
            x, indices, out,
            D1, K, L,
            J,
            N, J * K * L,
            2.0,
            BLOCK_L=BLOCK_L,
        )
        return out
