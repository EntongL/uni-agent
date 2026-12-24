import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_kernel(x_ptr, out_ptr,
                 outer_size, dim_size, inner_size,
                 n_rows,
                 BLOCK_OUTER: tl.constexpr, BLOCK_DIM: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    # total number of rows (outer * inner)
    rows = outer_size * inner_size

    for base in range(pid, rows, nprog):
        outer = base // inner_size
        inner = base % inner_size

        acc = tl.zeros((BLOCK_DIM,), dtype=tl.float32)
        for d0 in range(0, dim_size, BLOCK_DIM):
            d = d0 + tl.arange(0, BLOCK_DIM)
            dmask = d < dim_size
            offs = ((outer * dim_size + d) * inner_size + inner).to(tl.int64)
            v = tl.load(x_ptr + offs, mask=dmask, other=0.0)
            acc += v
        mean = tl.sum(acc) / dim_size

        ooff = (outer * inner_size + inner).to(tl.int64)
        tl.store(out_ptr + ooff, mean)


class ModelNew(nn.Module):
    def __init__(self, dim: int = 1):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        ndim = x.dim()
        # normalize dim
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
        BLOCK_OUTER = 1
        BLOCK_DIM = 256
        grid = (256,)
        _mean_kernel[grid](
            x, out,
            outer_size, dim_size, inner_size,
            n_rows,
            BLOCK_OUTER=BLOCK_OUTER, BLOCK_DIM=BLOCK_DIM,
            num_warps=8,
        )
        return out
