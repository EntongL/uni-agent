import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, dim0: tl.constexpr, dim1: tl.constexpr, dim2: tl.constexpr, dim3: tl.constexpr):
    pid = tl.program_id(0)
    batch_idx = pid

    total_out = dim2 * dim3
    TILE: tl.constexpr = 64
    CH_TILE: tl.constexpr = 32

    for offset in range(0, total_out, TILE):
        out_idx = offset + tl.arange(0, TILE)
        mask = out_idx < total_out
        d2_idx = out_idx // dim3
        d3_idx = out_idx % dim3

        base = batch_idx * dim1 * dim2 * dim3
        out_offsets = (d2_idx * dim3 + d3_idx)

        # Reduce over dim1 in chunks of CH_TILE
        max_val = tl.full([TILE], float('-inf'), dtype=tl.float32)
        for ch_start in range(0, dim1, CH_TILE):
            ch_offsets = (ch_start + tl.arange(0, CH_TILE))[:, None] * (dim2 * dim3)
            mask_2d = mask[None, :]
            vals = tl.load(x_ptr + base + ch_offsets + out_offsets[None, :], mask=mask_2d, other=float('-inf'))
            chunk_max = tl.max(vals, axis=0)
            max_val = tl.maximum(max_val, chunk_max)

        result = tl.log2(max_val)

        out_base = batch_idx * dim2 * dim3
        tl.store(out_ptr + out_base + d2_idx * dim3 + d3_idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        dim0, dim1, dim2, dim3 = shape[0], shape[1], shape[2], shape[3]
        out = torch.empty((dim0, 1, dim2, dim3), device=x.device, dtype=x.dtype)
        grid = (dim0,)
        _max_log2_kernel[grid](x, out, dim0, dim1, dim2, dim3)
        return out
