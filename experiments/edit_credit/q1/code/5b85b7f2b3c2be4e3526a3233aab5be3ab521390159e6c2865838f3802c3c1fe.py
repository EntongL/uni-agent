import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_kernel(x_ptr, out_ptr,
                 dim_size, inner_size,
                 BLOCK: tl.constexpr):
    row = tl.program_id(0)
    outer = row // inner_size
    inner = row % inner_size

    offs = tl.arange(0, BLOCK)
    mask = offs < dim_size
    ptrs = ((outer * dim_size + offs) * inner_size + inner).to(tl.int64)
    v = tl.load(x_ptr + ptrs, mask=mask, other=0.0)
    mean = tl.sum(v) / dim_size

    ooff = (outer * inner_size + inner).to(tl.int64)
    tl.store(out_ptr + ooff, mean)


class ModelNew(nn.Module):
    def __init__(self, dim: int = 1):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        ndim = x.dim()
        d = self.dim % ndim

        shape = x.shape
        outer_size = 1
        for i in range(d):
            outer_size *= shape[i]
        dim_size = shape[d]
        inner_size = 1
        for i in range(d + 1, ndim):
            inner_size *= shape[i]

        out_shape = list(shape[:d]) + list(shape[d + 1:])
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        n_rows = outer_size * inner_size
        BLOCK = triton.next_power_of_2(dim_size)
        grid = (n_rows,)
        _mean_kernel[grid](
            x, out,
            dim_size, inner_size,
            BLOCK=BLOCK,
            num_warps=8,
        )
        return out
