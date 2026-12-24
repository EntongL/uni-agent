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
    BLOCK_OUT: tl.constexpr,
    BLOCK_IN: tl.constexpr,
):
    # Each program handles one output element (one reduction over dim).
    pid = tl.program_id(0)
    if pid >= n_out:
        return

    # Decompose linear output index into (outer, inner) coordinates.
    outer = pid // n_inner
    inner = pid % n_inner

    base = in_ptr + outer * n_inner + inner
    acc = tl.full((), float("inf"), tl.float32)
    for off in range(0, n_outer, BLOCK_OUT):
        idx = off + tl.arange(0, BLOCK_OUT)
        mask = idx < n_outer
        ptrs = base + idx[:, None] * n_inner
        vals = tl.load(ptrs, mask=mask[:, None], other=float("inf"))
        row_min = tl.min(vals, axis=0)
        acc = tl.min(tl.minimum(acc, row_min))
    tl.store(out_ptr + pid, acc)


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

        BLOCK_IN = 1024
        while BLOCK_IN > n_inner:
            BLOCK_IN //= 2
        BLOCK_OUT = 16

        grid = (n_out,)
        _min_reduce_kernel[grid](
            x,
            output,
            n_out,
            n_inner,
            n_outer,
            BLOCK_OUT=BLOCK_OUT,
            BLOCK_IN=BLOCK_IN,
        )
        return output
