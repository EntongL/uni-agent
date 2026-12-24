import torch
import triton
import triton.language as tl


@triton.jit
def _topk_clamp_kernel(x_ptr, out_ptr, M, N, K, min_val, BLOCK_SIZE: tl.constexpr):
    # One program per row. x is [M, N] row-major; out is [M, K].
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float('-inf'))

    # Iteratively select the K largest values in this row.
    for i in range(K):
        m = tl.max(x)
        # zero out one occurrence of the current max so it is not re-selected
        x = tl.where(x == m, float('-inf'), x)
        # store the i-th largest value, clamped to min_val
        val = tl.maximum(m, min_val)
        tl.store(out_ptr + row * K + i, val)


class ModelNew(torch.nn.Module):
    def __init__(self, k: int, min_val: float):
        super().__init__()
        self.k = k
        self.min_val = min_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, N = x.shape
        out = torch.empty(M, self.k, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        grid = (M,)
        _topk_clamp_kernel[grid](x, out, M, N, self.k, self.min_val, BLOCK_SIZE=BLOCK_SIZE)
        return out
