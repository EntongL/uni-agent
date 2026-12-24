import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr):
    # x shape: [64, 128, 512, 1024], reduce along dim=1 (size 128)
    # output shape: [64, 1, 512, 1024]
    # Simple approach: each program handles a chunk of output elements
    # For each output element, load 128 scalars and find max
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    # Total output elements: 64 * 512 * 1024 = 33554432
    # Process 1 output element per iteration
    # With 256 progs, each does 33554432/256 = 131072 iterations
    # That's too many. Let's vectorize over i3 dim.
    # Process 8 output elements at a time (i3 dim, contiguous)
    # Total groups: 64 * 512 * 128 = 4194304
    # With 256 progs: 4194304/256 = 16384 iterations each

    # Actually let's just do it element by element but with a smaller stride
    # The key insight: x is [64, 128, 512, 1024] in row-major
    # For output[i0, 0, i2, i3], we need max of x[i0, :, i2, i3]
    # x[i0, i1, i2, i3] is at offset i0*128*512*1024 + i1*512*1024 + i2*1024 + i3
    # These 128 values are strided by 512*1024 = 524288

    # Let's use a 2D approach: process a block of consecutive i3 values
    # For a fixed (i0, i2), process i3 in blocks of 8
    # Load x[i0, :, i2, i3_block] as [128, 8]
    # That's 1024 elements per load - should be fine

    i3_block_size: tl.constexpr = 8
    i3_offsets = tl.arange(0, i3_block_size)
    i1_offsets = tl.arange(0, 128)

    # Total (i0, i2, i3_block) combinations: 64 * 512 * (1024/8) = 64*512*128 = 4194304
    total_blocks = 64 * 512 * 128
    blocks_per_prog = total_blocks // num_progs  # 16384

    for b in range(blocks_per_prog):
        block_idx = pid * blocks_per_prog + b
        i3_block = block_idx % 128
        rem = block_idx // 128
        i2 = rem % 512
        i0 = rem // 512

        # Load [128, 8] block
        base = i0 * 128 * 512 * 1024 + i2 * 1024 + i3_block * i3_block_size
        vals = tl.load(x_ptr + base + i1_offsets[:, None] * 512 * 1024 + i3_offsets[None, :])
        result = tl.log2(tl.max(vals, axis=0))
        out_base = i0 * 512 * 1024 + i2 * 1024 + i3_block * i3_block_size
        tl.store(out_ptr + out_base + i3_offsets, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty((x.shape[0], 1, x.shape[2], x.shape[3]), device=x.device, dtype=x.dtype)
        grid = (256,)
        _max_log2_kernel[grid](x, out)
        return out
