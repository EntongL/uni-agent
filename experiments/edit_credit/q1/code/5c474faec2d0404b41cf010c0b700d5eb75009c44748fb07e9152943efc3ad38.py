import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_row_kernel(X_ptr, O_ptr,
                     n_rows, K: tl.constexpr, D: tl.constexpr,
                     BLOCK_R: tl.constexpr):
    # Each program processes BLOCK_R rows
    pid = tl.program_id(0)
    row_start = pid * BLOCK_R

    row_offsets = tl.arange(0, BLOCK_R)
    d_offsets = tl.arange(0, D)

    # Load a 2D tile: [BLOCK_R, D]
    row_mask = (row_start + row_offsets) < n_rows
    x_ptrs = X_ptr + (row_start + row_offsets)[:, None] * D + d_offsets[None, :]
    tile = tl.load(x_ptrs, mask=row_mask[:, None], other=float('-inf'))

    # For each row, find top-K values
    # Strategy: iteratively find max, record, replace with -inf
    # We process element-by-element along D dimension
    # Since D is small (16), we can unroll

    # Create a "killed" mask [BLOCK_R, D]
    killed = tl.zeros([BLOCK_R, D], dtype=tl.int1)

    for k_i in tl.static_range(K):
        # Current active values
        active = tl.where(killed, float('-inf'), tile)
        # Max along D axis for each row
        cur_max = tl.max(active, axis=1)  # [BLOCK_R]
        # Store
        o_ptrs = O_ptr + (row_start + row_offsets) * K + k_i
        tl.store(o_ptrs, cur_max, mask=row_mask)
        # Kill the position(s) that achieved the max
        # For each row, kill where active == cur_max
        is_max = (active == cur_max[:, None]) & (~killed)
        killed = killed | is_max


class ModelNew(nn.Module):
    def __init__(self, dim=1, k=5):
        super().__init__()
        self.dim = dim
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_sq = torch.squeeze(x, dim=self.dim)
        k = self.k
        D = x_sq.shape[-1]
        leading_numel = x_sq.numel() // D
        x_2d = x_sq.contiguous().view(leading_numel, D)

        out = torch.empty((leading_numel, k), dtype=x_sq.dtype, device=x_sq.device)

        BLOCK_R = 8
        n_rows = leading_numel
        grid = (triton.cdiv(n_rows, BLOCK_R),)

        _topk_row_kernel[grid](
            x_2d, out,
            n_rows,
            K=k, D=D,
            BLOCK_R=BLOCK_R,
        )

        out_shape = list(x_sq.shape[:-1]) + [k]
        return out.view(out_shape)
