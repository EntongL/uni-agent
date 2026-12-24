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
    row = tl.program_id(0)
    x_base = x_ptr + row * N

    # First pass: find max and sum of exp(x - max) over the row.
    m = -float("inf")
    l = 0.0
    for start in range(0, N, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(x_base + cols, mask=mask, other=-float("inf"))
        m_new = tl.maximum(m, tl.max(x, axis=0))
        l = l * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
        m = m_new

    # Second pass: store softmax(x).sum(dim=1) == l / l == 1.0 for a full row.
    # Compute the actual sum of the normalized values for correctness.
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
        N = shape[-1]
        M = x.numel() // N
        x2 = x.reshape(M, N)
        out = torch.empty(M, dtype=x.dtype, device=x.device)

        BLOCK_N = 1024
        grid = (M,)
        _softmax_sum_kernel[grid](
            x2,
            out,
            M,
            N,
            BLOCK_N=BLOCK_N,
            num_warps=4,
        )
        return out.reshape(shape[:-1])


def get_inputs():
    x = torch.randn(16, 64, 128, 128)
    return [x]


def get_init_inputs():
    return []
