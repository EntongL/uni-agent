import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sum_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    for row in range(pid, M, npg):
        x_base = x_ptr + row * N

        # First pass: online max and sum of exp(x - max) over the row.
        m = -float("inf")
        l = 0.0
        for start in range(0, N, BLOCK_N):
            cols = start + tl.arange(0, BLOCK_N)
            mask = cols < N
            x = tl.load(x_base + cols, mask=mask, other=-float("inf"))
            m_new = tl.maximum(m, tl.max(x, axis=0))
            l = l * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
            m = m_new

        # Second pass: sum of the normalized softmax values over the row.
        total = 0.0
        for start in range(0, N, BLOCK_N):
            cols = start + tl.arange(0, BLOCK_N)
            mask = cols < N
            x = tl.load(x_base + cols, mask=mask, other=-float("inf"))
            total += tl.sum(tl.exp(x - m) / l, axis=0)

        tl.store(out_ptr + row, total)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        shape = x.shape
        # softmax over dim=1 (length N = shape[1]); one row per such vector.
        N = shape[1]
        M = x.numel() // N  # number of dim-1 vectors
        x2 = x.reshape(M, N)
        out = torch.empty(M, dtype=x.dtype, device=x.device)

        BLOCK_N = 1024
        grid = (256,)
        _softmax_sum_kernel[grid](
            x2,
            out,
            M,
            N,
            BLOCK_N=BLOCK_N,
            num_warps=4,
        )
        # out is [M]; reference returns shape with dim=1 removed.
        out_shape = list(shape)
        del out_shape[1]
        return out.reshape(out_shape)


def get_inputs():
    x = torch.randn(16, 64, 128, 128)
    return [x]


def get_init_inputs():
    return []
