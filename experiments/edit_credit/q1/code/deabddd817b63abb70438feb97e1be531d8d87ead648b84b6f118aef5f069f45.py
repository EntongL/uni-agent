import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr):
    # x shape: [64, 128, 512, 1024], reduce along dim=1 (size 128)
    # output shape: [64, 1, 512, 1024]
    # Grid: (256,) programs, each loops over its share of output elements
    # Use 2D tiling: each program handles a block of output elements
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    # Total output elements: 64 * 512 * 1024 = 33554432
    # Each program processes a chunk
    # Process in tiles of 1024 output elements (one i2 slice for a given i0)
    # There are 64 * 512 = 32768 such slices
    # With 256 programs, each handles 32768/256 = 128 slices

    slices_per_prog = 128  # 32768 / 256
    for s in range(slices_per_prog):
        slice_idx = pid * slices_per_prog + s
        i0 = slice_idx // 512
        i2 = slice_idx % 512
        # Load 128 values along dim=1 for all 1024 i3 values at once
        # x[i0, :, i2, :] has shape [128, 1024]
        # We want max along axis 0, giving [1024]
        i3_offsets = tl.arange(0, 1024)
        i1_offsets = tl.arange(0, 128)
        # Load [128, 1024] block
        # x index: i0 * 128*512*1024 + i1 * 512*1024 + i2 * 1024 + i3
        base = i0 * 128 * 512 * 1024 + i2 * 1024
        vals = tl.load(x_ptr + base + i1_offsets[:, None] * 512 * 1024 + i3_offsets[None, :])
        result = tl.log2(tl.max(vals, axis=0))
        # Store to out[i0, 0, i2, :]
        out_base = i0 * 512 * 1024 + i2 * 1024
        tl.store(out_ptr + out_base + i3_offsets, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty((x.shape[0], 1, x.shape[2], x.shape[3]), device=x.device, dtype=x.dtype)
        grid = (256,)
        _max_log2_kernel[grid](x, out)
        return out
