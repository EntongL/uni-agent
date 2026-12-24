import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, dim0: tl.constexpr, dim1: tl.constexpr, dim2: tl.constexpr, dim3: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    # Each program handles a subset of batch elements
    # dim0=64 batch elements, 256 programs
    # Each program handles dim0/num_progs batch elements (could be 0)
    # Better: each program handles one or more batch elements
    # With 256 programs and 64 batch elements, each program handles 64/256 < 1
    # So let's just have each program handle batch elements where batch_idx % num_progs == pid
    # Actually simplest: loop over all batch elements, but each program handles a subset

    # Let's use: program pid handles batch elements pid, pid+num_progs, pid+2*num_progs, ...
    # With 256 progs and 64 batches, only first 64 programs do work

    TILE: tl.constexpr = 32
    CH_TILE: tl.constexpr = 16

    for batch_idx in range(pid, dim0, num_progs):
        base = batch_idx * dim1 * dim2 * dim3
        out_base = batch_idx * dim2 * dim3
        total_out = dim2 * dim3

        for offset in range(0, total_out, TILE):
            out_idx = offset + tl.arange(0, TILE)
            mask = out_idx < total_out
            d2_idx = out_idx // dim3
            d3_idx = out_idx % dim3
            out_offsets = d2_idx * dim3 + d3_idx

            max_val = tl.full([TILE], float('-inf'), dtype=tl.float32)
            for ch_start in range(0, dim1, CH_TILE):
                ch_offsets = (ch_start + tl.arange(0, CH_TILE))[:, None] * (dim2 * dim3)
                vals = tl.load(x_ptr + base + ch_offsets + out_offsets[None, :], mask=mask[None, :], other=float('-inf'))
                chunk_max = tl.max(vals, axis=0)
                max_val = tl.maximum(max_val, chunk_max)

            result = tl.log2(max_val)
            tl.store(out_ptr + out_base + out_offsets, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        dim0, dim1, dim2, dim3 = shape[0], shape[1], shape[2], shape[3]
        out = torch.empty((dim0, 1, dim2, dim3), device=x.device, dtype=x.dtype)
        grid = (256,)
        _max_log2_kernel[grid](x, out, dim0, dim1, dim2, dim3)
        return out
