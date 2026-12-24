import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_isinf_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M
    row_off = rows + tl.arange(0, BLOCK_M)
    row_mask = row_off < M
    col_off = tl.arange(0, BLOCK_N)
    x = tl.load(x_ptr + row_off[:, None] * N + col_off[None, :],
                mask=row_mask[:, None], other=float('-inf'))
    x_max = tl.max(x, axis=1)
    e = tl.exp(x - x_max[:, None])
    e_sum = tl.sum(e, axis=1)
    sm = e / e_sum[:, None]
    inf = float('inf')
    out = (sm == inf) | (sm == -inf)
    tl.store(out_ptr + row_off[:, None] * N + col_off[None, :],
             out, mask=row_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        M = x.shape[0]
        N = x.shape[1]
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_M = 8
        grid = ((M + BLOCK_M - 1) // BLOCK_M,)
        _softmax_isinf_kernel[grid](
            x, out, M, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
