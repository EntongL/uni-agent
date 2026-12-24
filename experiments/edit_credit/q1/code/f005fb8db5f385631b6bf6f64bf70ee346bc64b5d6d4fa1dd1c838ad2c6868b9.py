import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_kernel(in_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    # Each program handles one row (one element of the reduced output).
    # Rows are assigned in a strided loop so that a fixed grid of 256
    # programs covers an arbitrary number of rows.
    for row in range(pid, N, nprog):
        base = in_ptr + row * N
        best_val = tl.full((), float("-inf"), dtype=tl.float32)
        best_idx = tl.zeros((), dtype=tl.int32)

        for start in range(0, N, BLOCK_SIZE):
            offs = start + tl.arange(0, BLOCK_SIZE)
            mask = offs < N
            vals = tl.load(base + offs, mask=mask, other=float("-inf"))
            local_idx = tl.argmax(vals, axis=0)
            local_val = tl.max(vals, axis=0)
            # Combine: keep the earlier (smaller) index on ties to match torch.argmax.
            better = local_val > best_val
            best_val = tl.where(better, local_val, best_val)
            best_idx = tl.where(better, start + local_idx, best_idx)

        tl.store(out_ptr + row, best_idx)


class ModelNew(nn.Module):
    def __init__(self, dim: int = 1):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dim = self.dim
        if dim < 0:
            dim = x.dim() + dim

        # Move the reduction dimension to the last axis so that each row
        # (contiguous block) corresponds to one argmax.
        perm = [d for d in range(x.dim()) if d != dim] + [dim]
        moved = x.permute(perm).contiguous()

        N = moved.shape[-1]
        num_rows = moved.numel() // N

        out = torch.empty(moved.shape[:-1], dtype=torch.int64, device=x.device)

        if num_rows == 0:
            inv_perm = [perm.index(i) for i in perm if i != dim]
            return out.permute(inv_perm)

        BLOCK_SIZE = 1024
        grid = (256,)
        _argmax_kernel[grid](moved, out, N, BLOCK_SIZE=BLOCK_SIZE)

        # Undo the permutation to restore the original output layout.
        # out has one fewer dim than x (the reduced dim was dropped), so
        # build the inverse permutation over the output dimensions.
        inv_perm = [perm.index(i) for i in perm if i != dim]
        return out.permute(inv_perm)
