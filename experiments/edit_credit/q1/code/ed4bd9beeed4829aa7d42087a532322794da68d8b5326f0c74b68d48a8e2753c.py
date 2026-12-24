import torch
import triton
import triton.language as tl


@triton.jit
def _topk_clamp_min_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    k,
    min_val,
    BLOCK_SIZE: tl.constexpr,
):
    """For each row of shape [M, N], find top-k largest values, clamp_min, store in descending order.
    Output shape: [M, k]."""
    row = tl.program_id(0)
    base = x_ptr + row * N

    # Load the entire row into registers
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float('-inf'))

    # Iteratively find the max k times
    for i in range(k):
        cur_max = tl.max(x)
        clamped = tl.maximum(cur_max, min_val)
        tl.store(out_ptr + row * k + i, clamped)
        # Remove one occurrence of the max
        x = tl.where(x == cur_max, float('-inf'), x)


class ModelNew(torch.nn.Module):
    def __init__(self, k: int, min_val: float):
        super().__init__()
        self.k = k
        self.min_val = min_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, N = x.shape
        out = torch.empty(M, self.k, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _topk_clamp_min_kernel[(M,)](
            x, out, M, N, self.k, self.min_val,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
