import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_kernel(x_ptr, out_ptr, N,
                   BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    best_val = tl.full((), float("-inf"), dtype=tl.float32)
    best_idx = tl.zeros((), dtype=tl.int64)

    for row in range(pid, N, nprog):
        base = x_ptr + row.to(tl.int64) * N
        for start in range(0, N, BLOCK_SIZE):
            offs = start + tl.arange(0, BLOCK_SIZE)
            mask = offs < N
            vals = tl.load(base + offs, mask=mask, other=float("-inf"))
            idx_in_block = tl.argmax(vals, axis=0)
            val_in_block = tl.max(vals, axis=0)
            if val_in_block > best_val:
                best_val = val_in_block
                best_idx = start + idx_in_block.to(tl.int64)

    tl.store(out_ptr + pid, best_idx)


class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shape = x.shape
        dim = self.dim
        if dim < 0:
            dim = x.dim() + dim
        outer = 1
        for i in range(dim):
            outer *= shape[i]
        N = shape[dim]
        inner = 1
        for i in range(dim + 1, x.dim()):
            inner *= shape[i]

        out_shape = list(shape)
        del out_shape[dim]
        out = torch.empty(out_shape, dtype=torch.int64, device=x.device)

        BLOCK_SIZE = 4096
        grid = (256,)
        _argmax_kernel[grid](x, out, outer, BLOCK_SIZE=BLOCK_SIZE, num_warps=4)
        return out
