import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_last_dim_kernel(X, Out,
                          K: tl.constexpr,
                          N: tl.constexpr,
                          BLOCK_N: tl.constexpr):
    # Each program handles one row of length N, produces top-K values sorted descending.
    # Row index is encoded in program_id(0)
    row_idx = tl.program_id(0)

    offs = tl.arange(0, BLOCK_N)
    mask = offs < N

    # Load the row
    x_ptrs = X + row_idx * N + offs
    vals = tl.load(x_ptrs, mask=mask, other=float('-inf'))

    # Iteratively extract top-K by finding argmax, recording value, masking that position
    # We need to track which positions have been "used"
    # For small N (power of 2 <= BLOCK_N), we can do this with a where chain

    # Store positions to mask out
    # Use a different strategy: maintain a "removed" mask
    removed = tl.zeros([BLOCK_N], dtype=tl.int1)

    for i in tl.range(0, K):
        # Mask out already-removed positions
        active_vals = tl.where(removed, float('-inf'), vals)
        # Find max value and its index
        cur_max = tl.max(active_vals, axis=0)
        # Find argmax (first occurrence)
        # argmax: find where active_vals == cur_max and not removed
        is_argmax = (active_vals == cur_max) & (~removed)
        # Get the index of argmax - use a trick: sum of (offs * is_argmax)
        # But we need to mask only that specific index
        # Alternative: just set removed where is_argmax
        removed = removed | is_argmax
        # Store the value
        out_ptr = Out + row_idx * K + i
        tl.store(out_ptr, cur_max)


class ModelNew(nn.Module):
    def __init__(self, dim=1, k=5):
        super().__init__()
        self.dim = dim
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_squeezed = torch.squeeze(x, dim=self.dim)
        k = self.k
        N = x_squeezed.shape[-1]

        orig_shape = x_squeezed.shape
        M = x_squeezed.numel() // N
        x_2d = x_squeezed.contiguous().view(M, N)

        out_2d = torch.empty((M, k), dtype=x_squeezed.dtype, device=x_squeezed.device)

        BLOCK_N = triton.next_power_of_2(N)

        grid = (M,)
        _topk_last_dim_kernel[grid](
            x_2d, out_2d,
            K=k,
            N=N,
            BLOCK_N=BLOCK_N,
        )

        out_shape = list(orig_shape[:-1]) + [k]
        return out_2d.view(out_shape)
