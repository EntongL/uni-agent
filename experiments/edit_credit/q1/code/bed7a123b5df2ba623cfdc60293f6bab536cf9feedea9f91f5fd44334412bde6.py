import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_dim0_kernel(X_ptr, OUT_ptr, M, N,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_n = tl.program_id(0)

    col_offsets = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    row_offsets = tl.arange(0, BLOCK_M)

    row_mask = row_offsets < M
    col_mask = col_offsets < N
    mask = row_mask[:, None] & col_mask[None, :]

    x = tl.load(X_ptr + row_offsets[:, None] * N + col_offsets[None, :], mask=mask)

    res = tl.cumsum(x, axis=0)

    tl.store(OUT_ptr + row_offsets[:, None] * N + col_offsets[None, :], res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        M, N = x.shape
        OUT = torch.empty_like(x)

        BLOCK_M = triton.next_power_of_2(M)
        BLOCK_N = triton.next_power_of_2(N)

        grid = (triton.cdiv(N, BLOCK_N),)
        _cumsum_dim0_kernel[grid](x, OUT, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)

        return OUT
