import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_reduce_kernel(
    in_ptr,
    out_ptr,
    reduce_len,
    in_stride_outer,
    in_stride_reduce,
    in_stride_inner,
    out_stride_outer,
    out_stride_inner,
    n_outer,
    n_inner,
    BLOCK_INNER: tl.constexpr,
    BLOCK_REDUCE: tl.constexpr,
):
    """Max reduction over the middle (reduce) dimension.

    Layout:
        in:  [n_outer, reduce_len, n_inner]
        out: [n_outer, n_inner]
    """
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    for tile in range(pid, n_inner, nprog):
        outer = tl.program_id(1)
        # column offset in inner dim
        inner = tile * BLOCK_INNER + tl.arange(0, BLOCK_INNER)
        inner_mask = inner < n_inner

        best = tl.full([BLOCK_INNER], float("-inf"), dtype=tl.float32)

        # loop over the reduce dimension in tiles
        for r0 in range(0, reduce_len, BLOCK_REDUCE):
            r = r0 + tl.arange(0, BLOCK_REDUCE)
            r_mask = r < reduce_len

            # 2D index: [BLOCK_REDUCE, BLOCK_INNER]
            offs = (
                outer * in_stride_outer
                + r[:, None] * in_stride_reduce
                + inner[None, :] * in_stride_inner
            )
            mask = r_mask[:, None] & inner_mask[None, :]
            vals = tl.load(in_ptr + offs, mask=mask, other=float("-inf"))
            best = tl.maximum(best, tl.max(vals, axis=0))

        out_offs = outer * out_stride_outer + inner * out_stride_inner
        tl.store(out_ptr + out_offs, best, mask=inner_mask)


class ModelNew(nn.Module):
    def __init__(self, dim: int = 1):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shape = x.shape
        if self.dim == 1:
            n_outer, reduce_len, n_inner = shape[0], shape[1], shape[2]
            out = torch.empty((n_outer, n_inner), dtype=x.dtype, device=x.device)
            in_stride_outer = reduce_len * n_inner
            in_stride_reduce = n_inner
            in_stride_inner = 1
            out_stride_outer = n_inner
            out_stride_inner = 1
            BLOCK_INNER = 128
            BLOCK_REDUCE = 64
            grid = (triton.cdiv(n_inner, BLOCK_INNER), n_outer)
            _max_reduce_kernel[grid](
                x,
                out,
                reduce_len,
                in_stride_outer,
                in_stride_reduce,
                in_stride_inner,
                out_stride_outer,
                out_stride_inner,
                n_outer,
                n_inner,
                BLOCK_INNER=BLOCK_INNER,
                BLOCK_REDUCE=BLOCK_REDUCE,
            )
            return out
        # Fallback for other dims: use torch
        return torch.max(x, dim=self.dim)[0]
