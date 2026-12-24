import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_reduce_kernel(in_ptr, out_ptr,
                        outer_size, inner_size,
                        n_out,
                        BLOCK_OUT: tl.constexpr, BLOCK_IN: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    for out_start in range(pid * BLOCK_OUT, n_out, nprog * BLOCK_OUT):
        out_offs = out_start + tl.arange(0, BLOCK_OUT)
        out_mask = out_offs < n_out

        acc = tl.zeros([BLOCK_OUT], dtype=tl.float32)
        for in_start in range(0, inner_size, BLOCK_IN):
            in_offs = in_start + tl.arange(0, BLOCK_IN)
            in_mask = in_offs < inner_size
            # full index: out_offs * inner_size + in_offs
            ptrs = in_ptr + out_offs[:, None] * inner_size + in_offs[None, :]
            mask = out_mask[:, None] & in_mask[None, :]
            tile = tl.load(ptrs, mask=mask, other=0.0)
            acc += tl.sum(tile, axis=1)

        mean = acc / inner_size
        out_ptrs = out_ptr + out_offs
        tl.store(out_ptrs, mean.to(out_ptrs.dtype.element_ty), mask=out_mask)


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

        BLOCK_OUT = 32
        BLOCK_IN = 1024

        # loop tiles with a fixed-ish grid; keep under 65535 programs
        nprog = 256
        grid = (nprog,)
        _mean_reduce_kernel[grid](
            x, out,
            outer_size, inner_size,
            n_out,
            BLOCK_OUT=BLOCK_OUT, BLOCK_IN=BLOCK_IN,
            num_warps=4,
        )
        return out
