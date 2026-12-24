import torch
import triton
import triton.language as tl


@triton.jit
def _cos_cumsum_kernel(X, Out, M, N, BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_n = offs_n < N

    # We need cumsum along dim 0 (M). Each program handles one column-block.
    # Load full column in tiles and accumulate.
    acc = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    for i in range(0, pid_m + 1):
        x = tl.load(X + i * N + offs_n, mask=mask_n, other=0.0)
        acc += tl.cos(x)
    # acc now holds cumsum value for row pid_m across this column block
    tl.store(Out + pid_m * N + offs_n, acc, mask=mask_n)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(max(1, N))
        grid = (M, triton.cdiv(N, BLOCK_SIZE))
        _cos_cumsum_kernel[grid](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
