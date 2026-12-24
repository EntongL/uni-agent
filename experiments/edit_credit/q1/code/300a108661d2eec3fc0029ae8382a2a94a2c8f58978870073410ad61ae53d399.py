import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, dim1_size, dim2_size, TILE_D1: tl.constexpr):
    # x shape: [dim0, dim1, dim2, 1024]
    # Reduce along dim1, output shape: [dim0, 1, dim2, 1024]
    # Each program handles one (dim0, dim2) slice
    pid = tl.program_id(0)
    dim3_size: tl.constexpr = 1024
    d2 = pid % dim2_size
    d0 = pid // dim2_size

    # Base offset for x[d0, :, d2, :]
    base = d0 * dim1_size * dim2_size * dim3_size + d2 * dim3_size

    offsets_d3 = tl.arange(0, dim3_size)

    # Iterate over dim1 in tiles
    max_val = tl.full([dim3_size], float('-inf'), dtype=tl.float32)
    for d1_start in range(0, dim1_size, TILE_D1):
        offsets_d1 = d1_start + tl.arange(0, TILE_D1)
        block = x_ptr + base + offsets_d1[:, None] * dim2_size * dim3_size + offsets_d3[None, :]
        vals = tl.load(block)
        tile_max = tl.max(vals, axis=0)
        max_val = tl.maximum(max_val, tile_max)

    result = tl.log2(max_val)

    # Store result
    out_base = d0 * dim2_size * dim3_size + d2 * dim3_size
    tl.store(out_ptr + out_base + offsets_d3, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        dim0, dim1, dim2, dim3 = x.shape
        out = torch.empty((dim0, 1, dim2, dim3), dtype=x.dtype, device=x.device)
        grid = (dim0 * dim2,)
        _max_log2_kernel[grid](x, out, dim1, dim2, TILE_D1=32)
        return out
