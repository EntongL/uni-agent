import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_reduce_kernel(
    in_ptr,
    out_ptr,
    n_out,
    n_inner,
    n_outer,
    n_per_program,
    BLOCK_OUT: tl.constexpr,
    BLOCK_IN: tl.constexpr,
):
    # pid1 is a fixed 256 used to split the outer reduction dimension across
    # programs; pid0 strides over the output elements.
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    nprog0 = tl.num_programs(0)

    for o in range(pid0, n_out, nprog0):
        outer = o // n_inner
        inner = o % n_inner

        base = in_ptr + outer * n_inner + inner
        acc = tl.full((), float("inf"), tl.float32)
        # Each pid1 program covers a contiguous chunk of the outer dimension.
        for off in range(pid1 * n_per_program, (pid1 + 1) * n_per_program, BLOCK_OUT):
            idx = off + tl.arange(0, BLOCK_OUT)
            mask = idx < n_outer
            ptrs = base + idx[:, None] * n_inner
            vals = tl.load(ptrs, mask=mask[:, None], other=float("inf"))
            row_min = tl.min(vals, axis=0)
            acc = tl.min(tl.minimum(acc, row_min))

        # Reduce partial results across the pid1 programs atomically.
        tl.atomic_min(out_ptr + o, acc)


class ModelNew(nn.Module):
    def __init__(self, dim: int = 1):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shape = x.shape
        if self.dim < 0:
            self.dim += x.dim()
        dim = self.dim
        n_inner = shape[dim]
        n_outer = 1
        for i in range(x.dim()):
            if i != dim:
                n_outer *= shape[i]
        n_out = n_outer * n_inner

        out_shape = list(shape)
        del out_shape[dim]
        output = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        output.fill_(float("inf"))

        BLOCK_IN = 1024
        while BLOCK_IN > n_inner:
            BLOCK_IN //= 2
        BLOCK_OUT = 16

        # Fixed grid: (256, 256) = 65536 total programs (each dim <= 65535).
        # pid0 strides over output elements; pid1 splits the outer reduction.
        grid = (256, 256)
        n_per_program = (n_outer + 255) // 256
        _min_reduce_kernel[grid](
            x,
            output,
            n_out,
            n_inner,
            n_outer,
            n_per_program,
            BLOCK_OUT=BLOCK_OUT,
            BLOCK_IN=BLOCK_IN,
        )
        return output
