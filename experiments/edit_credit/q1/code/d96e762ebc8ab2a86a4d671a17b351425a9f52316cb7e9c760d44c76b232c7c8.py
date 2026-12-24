import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_nansum_fused(
    x_ptr, out_ptr,
    M, N, repeats, dim,
    BLOCK: tl.constexpr,
):
    # Fused kernel: repeat_interleave along dim then nansum along dim.
    # dim=0: x[M,N] -> repeat_interleave -> [M*repeats, N] -> nansum(dim=0) -> [N]
    # dim=1: x[M,N] -> repeat_interleave -> [M, N*repeats] -> nansum(dim=1) -> [M]
    if dim == 0:
        # For each output column, sum over all M*repeats rows.
        # Row r in repeated tensor comes from source row r // repeats.
        # So for source row i, it appears `repeats` times, contributing repeats * x[i, col].
        col = tl.program_id(0)
        col_off = col * BLOCK + tl.arange(0, BLOCK)
        col_mask = col_off < N
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for r in range(0, M):
            val = tl.load(x_ptr + r * N + col_off, mask=col_mask, other=0.0)
            val = tl.where(val != val, 0.0, val)
            acc += val * repeats
        tl.store(out_ptr + col_off, acc, mask=col_mask)
    else:
        # For each output row, sum over all N*repeats cols.
        # Col c in repeated tensor comes from source col c // repeats.
        # So for source col j, it appears `repeats` times, contributing repeats * x[row, j].
        row = tl.program_id(0)
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for c in range(0, N):
            col_off = c * BLOCK + tl.arange(0, BLOCK)
            col_mask = col_off < N
            val = tl.load(x_ptr + row * N + col_off, mask=col_mask, other=0.0)
            val = tl.where(val != val, 0.0, val)
            acc += val * repeats
        tl.store(out_ptr + row, tl.sum(acc))


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, dim):
        super().__init__()
        self.repeats = repeats
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        if self.dim == 0:
            result_shape = (N,)
            grid = (triton.cdiv(N, 128),)
        else:
            result_shape = (M,)
            grid = (M,)
        result = torch.empty(result_shape, dtype=x.dtype, device=x.device)
        _repeat_interleave_nansum_fused[grid](
            x, result, M, N, self.repeats, self.dim, BLOCK=128
        )
        return result
