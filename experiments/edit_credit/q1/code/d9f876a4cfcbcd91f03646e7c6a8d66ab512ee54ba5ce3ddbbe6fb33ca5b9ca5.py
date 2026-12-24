import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, total_elements, BLOCK: tl.constexpr):
    # Simple approach: treat x as [64, 128, 512, 1024]
    # We need out[b,0,d2,d3] = log2(max_c x[b,c,d2,d3])
    #
    # Alternative view: reshape x to [64, 128, 524288]
    # For each of the 524288 positions in the last dim, find max over 128.
    #
    # Let's use a 2D grid approach but with grid=256.
    # Each program handles a chunk of the flattened output.
    #
    # Key insight: x[b,c,d2,d3] in memory is at offset:
    #   (b * 128 + c) * 524288 + d2 * 1024 + d3
    # For fixed b, the 128 slices x[b,c,:] are contiguous blocks of 524288.
    #
    # For a given output position (d2, d3) within batch b:
    #   We need x[b,0,d2,d3], x[b,1,d2,d3], ..., x[b,127,d2,d3]
    #   These are at offsets: b*128*524288 + c*524288 + d2*1024 + d3
    #   = (b*128 + c)*524288 + d2*1024 + d3
    #   Stride between consecutive c values: 524288
    #
    # This is a strided reduction. Let's just do it element by element.
    # Each program handles BLOCK output elements.
    # For each output element, loop over 128 c values.

    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    # Total output: 64 * 524288 = 33554432
    # Process in blocks of BLOCK
    for i in range(pid * BLOCK, 33554432, num_progs * BLOCK):
        # i is the start index in the output
        # out_flat[i + j] for j in [0, BLOCK)
        # out_flat index = b * 524288 + d2 * 1024 + d3
        # b = i // 524288, rem = i % 524288, d2 = rem // 1024, d3 = rem % 1024
        # Since BLOCK=32 and 1024 % 32 == 0, all elements in this block share b, d2
        b = i // 524288
        rem = i % 524288
        d2 = rem // 1024
        d3 = rem % 1024

        # For j in [0, BLOCK): output element is at (b, d2, d3+j)
        # x[b, c, d2, d3+j] = (b*128 + c)*524288 + d2*1024 + d3 + j
        #                    = b*128*524288 + c*524288 + d2*1024 + d3 + j
        base = b * 128 * 524288 + d2 * 1024 + d3

        # Load BLOCK output positions, reduce over 128 c values
        # For each c, load x[base + c*524288 + j] for j in [0,BLOCK)
        # These are contiguous in memory for fixed c!
        m = tl.full([BLOCK], float('-inf'), dtype=tl.float32)
        for c in range(128):
            vals = tl.load(x_ptr + base + c * 524288 + tl.arange(0, BLOCK))
            m = tl.maximum(m, vals)
        result = tl.log2(m)
        tl.store(out_ptr + i + tl.arange(0, BLOCK), result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((64, 1, 512, 1024), dtype=x.dtype, device=x.device)
        BLOCK = 32
        grid = (256,)
        _max_log2_kernel[grid](
            x, out, 33554432,
            BLOCK=BLOCK,
            num_warps=1,
        )
        return out
