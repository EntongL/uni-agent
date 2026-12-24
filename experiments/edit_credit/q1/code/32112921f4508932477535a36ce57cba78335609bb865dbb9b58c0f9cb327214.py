import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_kernel(x_ptr, out_ptr, N, stride_row,
                   BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    base = x_ptr + row * stride_row

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    vals = tl.load(base + offs, mask=mask, other=float("-inf"))
    idx = tl.argmax(vals, axis=0)

    tl.store(out_ptr + row, idx.to(tl.int64))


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

        BLOCK_SIZE = triton.next_power_of_2(N)
        grid = (outer,)
        _argmax_kernel[grid](x, out, N, inner, BLOCK_SIZE=BLOCK_SIZE, num_warps=4)
        return out
