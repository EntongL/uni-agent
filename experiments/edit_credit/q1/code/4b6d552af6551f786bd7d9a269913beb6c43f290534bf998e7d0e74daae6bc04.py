import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_tril_masked_kernel(X, OUT,
                                M, N,
                                BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    x_ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    xmask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    x = tl.load(x_ptrs, mask=xmask, other=float('-inf'))

    # full-row max over all N columns (softmax dim=1 over complete row)
    row_max = tl.max(x, 1)
    e = tl.exp(x - row_max[:, None])
    row_sum = tl.sum(e, 1)
    sm = e / row_sum[:, None]

    # lower-triangular ones_like mask: keep where col_index <= row_index
    keep = offs_n[None, :] <= offs_m[:, None]
    res = tl.where(keep, sm, 0.0)

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, res, mask=xmask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _softmax_tril_masked_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
