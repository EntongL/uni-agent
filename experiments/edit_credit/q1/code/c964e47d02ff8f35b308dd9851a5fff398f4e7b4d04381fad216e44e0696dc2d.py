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
    SCALE,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < (K * L)
    kl = offs % L
    k = offs // L
    j = pid % J
    rem = pid // J
    n = rem // (K * L)
    m = rem % (K * L)

    # gather index (scalar): x[n, idx[n, j, k, l], k, l]
    idx = tl.load(idx_ptr + (n * J + j) * K * L + m)

    # load value is scalar (scalar gather idx) -> use a scalar pointer
    src = n * D1 * D2 * D3 + idx * D2 * D3 + k * L + kl
    x = tl.load(x_ptr + src)

    # scaling (scalar)
    out = x * SCALE + 0.0

    # store pointer is a block -> matches block value (scalar broadcast)
    dst = n * J * K * L + j * K * L + m + offs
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

        BLOCK_SIZE = triton.next_power_of_2(K * L)
        grid = (N * J * K * L,)
        _mul_gather_kernel[grid](
            x, indices, out,
            N, D1, K, L,
            J, K, L,
            2.0,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
