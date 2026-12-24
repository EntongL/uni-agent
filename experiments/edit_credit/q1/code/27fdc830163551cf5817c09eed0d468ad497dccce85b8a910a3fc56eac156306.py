import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(x_ptr, out_ptr, total_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    # Each program handles a chunk of the dim-1 (size 128) reduction for a set of rows
    # x shape: (64, 128, 512, 1024), reduce over dim=1 (size 128)
    # We process elements along the flattened (dim2, dim3) = 512*1024 = 524288 per (batch, )
    # Strategy: each program handles one batch element's portion
    # Total output elements: 64 * 512 * 1024 = 33554432
    # For each output element (b, i, j), we need max over k in [0,128) of x[b,k,i,j]
    # x is contiguous: x[b, k, i, j] at offset b*128*512*1024 + k*512*1024 + i*1024 + j

    # Process output elements in tiles
    # output index: b * 524288 + i * 1024 + j
    # For a given output element at flat index `idx`:
    #   b = idx // 524288
    #   rem = idx % 524288
    #   i = rem // 1024
    #   j = rem % 1024
    #   x offset for k: b * 128 * 524288 + k * 524288 + i * 1024 + j

    D23 = 512 * 1024  # 524288
    D1 = 128

    # Loop over output elements in tiles of BLOCK
    for tile_start in range(pid * BLOCK, total_elements, num_progs * BLOCK):
        offs = tile_start + tl.arange(0, BLOCK)
        mask = offs < total_elements

        b = offs // D23
        rem = offs % D23
        i = rem // 1024
        j = rem % 1024

        # Base offset into x for this output element (k=0)
        # x[b, 0, i, j] is at b * D1 * D23 + 0 * D23 + i * 1024 + j
        base = b * D1 * D23 + i * 1024 + j

        # Reduce over k in [0, 128)
        # Load in chunks to keep register usage manageable
        CHUNK = 32
        result = tl.full([BLOCK], float('-inf'), dtype=tl.float32)
        for k_chunk in range(0, D1, CHUNK):
            k_offs = k_chunk + tl.arange(0, CHUNK)
            # x[b, k, i, j] for each k in k_offs
            # offset: base + k * D23
            x_vals = tl.load(x_ptr + base[None, :] + k_offs[:, None] * D23,
                             mask=mask[None, :], other=float('-inf'))
            chunk_max = tl.max(x_vals, axis=0)
            result = tl.maximum(result, chunk_max)

        # Sigmoid
        y = tl.sigmoid(result)
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # x shape: (64, 128, 512, 1024)
        # Output shape: (64, 1, 512, 1024)
        out = torch.empty((shape[0], 1, shape[2], shape[3]), dtype=x.dtype, device=x.device)
        total_elements = shape[0] * shape[2] * shape[3]
        BLOCK = 1024
        grid = (256,)
        _max_sigmoid_kernel[grid](x, out, total_elements, BLOCK=BLOCK)
        return out
