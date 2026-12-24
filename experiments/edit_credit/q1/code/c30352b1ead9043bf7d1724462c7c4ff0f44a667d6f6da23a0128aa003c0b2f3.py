import torch
import triton
import triton.language as tl


@triton.jit
def _topk_clamp_kernel(x_ptr, out_ptr, N, K, min_val, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=float('-inf'))

    # Iteratively select the K largest values.
    for i in range(K):
        m = tl.max(x)
        # zero out one occurrence of the current max so it is not re-selected
        x = tl.where(x == m, float('-inf'), x)
        # store the i-th largest value, clamped to min_val
        val = tl.maximum(m, min_val)
        tl.store(out_ptr + i, val)


class ModelNew(torch.nn.Module):
    def __init__(self, k: int, min_val: float):
        super().__init__()
        self.k = k
        self.min_val = min_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = x.numel()
        out = torch.empty(self.k, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _topk_clamp_kernel[grid](x, out, N, self.k, self.min_val, BLOCK_SIZE=BLOCK_SIZE)
        return out
