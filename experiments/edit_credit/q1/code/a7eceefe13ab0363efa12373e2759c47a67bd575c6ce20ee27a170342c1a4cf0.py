import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _index_select_neg(
    x_ptr,
    index_ptr,
    out_ptr,
    outer_size,   # product of sizes before the selected dim
    dim_size,     # size of the selected dim in x
    inner_size,   # product of sizes after the selected dim
    n_idx,        # len(index)
    total,        # outer_size * n_idx * inner_size
    BLOCK: tl.constexpr,
):
    # out[outer, k, inner] = -x[outer, index[k], inner]
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    for start in range(pid * BLOCK, total, npg * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        # decompose linear output offset: offs = (outer * n_idx + k) * inner_size + inner
        inner = offs % inner_size
        row = offs // inner_size            # outer * n_idx + k
        k = row % n_idx
        outer = row // n_idx

        idx = tl.load(index_ptr + k, mask=mask, other=0)
        x_off = (outer * dim_size + idx) * inner_size + inner
        val = tl.load(x_ptr + x_off, mask=mask, other=0.0)
        tl.store(out_ptr + offs, -val, mask=mask)


def _fold_product(values):
    result = 1
    for value in values:
        result *= value
    return result


class ModelNew(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, x, dim, index):
        dim = int(dim)
        ndim = x.ndim
        shape = x.shape
        n_idx = index.shape[0]
        outer_size = _fold_product(shape[:dim])
        inner_size = _fold_product(shape[dim + 1:])
        dim_size = shape[dim]

        out_shape = list(shape)
        out_shape[dim] = n_idx
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        total = outer_size * n_idx * inner_size
        if total == 0:
            return out
        BLOCK = 1024
        grid = (256,)
        _index_select_neg[grid](
            x, index, out,
            outer_size, dim_size, inner_size, n_idx, total,
            BLOCK=BLOCK,
        )
        return out
