import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_kernel(x_ptr, out_ptr, N, stride_row,
                   BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    base = x_ptr + row * stride_row

    best_val = tl.full((), float("-inf"), dtype=tl.float32)
    best_idx = tl.zeros((), dtype=tl.int64)

    for start in range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        vals = tl.load(base + offs, mask=mask, other=float("-inf"))
        # Per-tile argmax and max are scalar reductions (no tensor indexing).
        local_idx = tl.argmax(vals, axis=0)
        local_val = tl.max(vals, axis=0)
        better = local_val > best_val
        best_val = tl.where(better, local_val, best_val)
        best_idx = tl.where(better, start + local_idx.to(tl.int64), best_idx)

    tl.store(out_ptr + row, best_idx)


class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shape = x.shape
        ndim = x.dim()
        dim = self.dim
        if dim < 0:
            dim = ndim + dim

        outer = int(torch.tensor(shape[:dim]).prod()) if dim > 0 else 1
        N = shape[dim]
        inner = int(torch.tensor(shape[dim + 1:]).prod()) if dim + 1 < ndim else 1

        out_shape = list(shape[:dim]) + list(shape[dim + 1:])
        out = torch.empty(out_shape, dtype=torch.int64, device=x.device)

        BLOCK_SIZE = 4096
        grid = (outer,)
        _argmax_kernel[grid](x, out, N, inner, BLOCK_SIZE=BLOCK_SIZE, num_warps=4)
        return out
