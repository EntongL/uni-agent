import torch
import triton
import triton.language as tl


@triton.jit
def _topk_clamp_min_kernel(
    x_ptr,
    out_ptr,
    N,
    k,
    min_val,
    BLOCK_SIZE: tl.constexpr,
):
    """Find top-k largest values from a flattened 1D tensor, clamp_min, store in descending order."""
    # Load all elements into a register tile
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=float('-inf'))

    # Iteratively find the max k times
    for i in range(k):
        # Find the maximum value
        cur_max = tl.max(x)
        # Store clamped value at position i
        clamped = tl.maximum(cur_max, min_val)
        tl.store(out_ptr + i, clamped)
        # Remove the max element (set to -inf)
        x = tl.where(x == cur_max, float('-inf'), x)


class ModelNew(torch.nn.Module):
    def __init__(self, k: int, min_val: float):
        super().__init__()
        self.k = k
        self.min_val = min_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = x.numel()
        out = torch.empty(self.k, dtype=x.dtype, device=x.device)
        # BLOCK_SIZE must be a power of 2 >= N
        BLOCK_SIZE = triton.next_power_of_2(N)
        _topk_clamp_min_kernel[(1,)](
            x, out, N, self.k, self.min_val,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
