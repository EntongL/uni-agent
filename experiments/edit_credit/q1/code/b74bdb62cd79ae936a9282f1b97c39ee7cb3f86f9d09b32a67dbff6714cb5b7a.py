import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, dim0: tl.constexpr, dim1: tl.constexpr, dim2: tl.constexpr, dim3: tl.constexpr):
    pid = tl.program_id(0)
    # pid is batch index (0..dim0-1)
    batch_idx = pid

    total_out = dim2 * dim3
    TILE: tl.constexpr = 256

    for offset in range(0, total_out, TILE):
        out_idx = offset + tl.arange(0, TILE)
        mask = out_idx < total_out
        d2_idx = out_idx // dim3
        d3_idx = out_idx % dim3

        # x shape: [dim0, dim1, dim2, dim3]
        # x[batch_idx, ch, d2, d3] for ch in 0..dim1-1
        # address = batch_idx * dim1*dim2*dim3 + ch * dim2*dim3 + d2 * dim3 + d3
        # We load a 2D tile: [dim1, TILE]
        # x_ptr + batch_idx * (dim1*dim2*dim3) + ch * (dim2*dim3) + d2_idx * dim3 + d3_idx
        # ch is arange(0, dim1), d2_idx and d3_idx are [TILE]
        # So the address is: base + ch[:, None] * (dim2*dim3) + (d2_idx * dim3 + d3_idx)[None, :]
        base = batch_idx * dim1 * dim2 * dim3
        ch_offsets = tl.arange(0, dim1)[:, None] * (dim2 * dim3)
        out_offsets = (d2_idx * dim3 + d3_idx)[None, :]
        mask_2d = mask[None, :]

        vals = tl.load(x_ptr + base + ch_offsets + out_offsets, mask=mask_2d, other=float('-inf'))
        result = tl.max(vals, axis=0)
        result = tl.log2(result)

        # out shape: [dim0, 1, dim2, dim3]
        # out[batch_idx, 0, d2, d3]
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
