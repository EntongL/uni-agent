import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_reduce_kernel(in_ptr, out_ptr,
                        inner_size, n_out,
                        BLOCK_IN: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    for row in range(pid, n_out, nprog):
        base = in_ptr + row * inner_size
        acc = tl.zeros([BLOCK_IN], dtype=tl.float32)
        for in_start in range(0, inner_size, BLOCK_IN):
            offs = in_start + tl.arange(0, BLOCK_IN)
            mask = offs < inner_size
            tile = tl.load(base + offs, mask=mask, other=0.0)
            acc += tile
        mean = tl.sum(acc, axis=0) / inner_size
        tl.store(out_ptr + row, mean.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, dim: int = 1):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shape = list(x.shape)
        dim = self.dim
        if dim < 0:
            dim = len(shape) + dim

        outer_size = 1
        for i in range(dim):
            outer_size *= shape[i]
        inner_size = shape[dim]
        tail_size = 1
        for i in range(dim + 1, len(shape)):
            tail_size *= shape[i]

        out_shape = shape[:dim] + shape[dim + 1:]
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        n_out = outer_size * tail_size
        if n_out == 0:
            return out

        BLOCK_IN = 1024
        nprog = 256
        grid = (nprog,)
        _mean_reduce_kernel[grid](
            x, out,
            inner_size, n_out,
            BLOCK_IN=BLOCK_IN,
            num_warps=4,
        )
        return out
