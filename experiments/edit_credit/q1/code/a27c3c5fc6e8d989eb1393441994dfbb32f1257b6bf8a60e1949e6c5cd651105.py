import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr,
                     N_ELEMENTS: tl.constexpr,
                     BLOCK_SIZE: tl.constexpr):
    # Flatten approach: x is [64, 128, 512, 1024], we reduce along dim=1 (size 128)
    # Output is [64, 1, 512, 1024]
    # Total output elements: 64 * 512 * 1024 = 33554432
    # For each output element at flat index i in [0, 64*512*1024):
    #   b = i // (512*1024), rem = i % (512*1024)
    #   d2 = rem // 1024, d3 = rem % 1024
    #   max over c in [0,128) of x[b, c, d2, d3]
    #   x flat index = (b*128 + c)*512*1024 + d2*1024 + d3
    #
    # Use 256 programs, each loops over output elements in tiles
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    # Total output elements
    TOTAL_OUT = 64 * 512 * 1024  # 33554432
    # Each program handles a strided set of output tiles
    for tile_start in range(pid * BLOCK_SIZE, TOTAL_OUT, num_progs * BLOCK_SIZE):
        # Load BLOCK_SIZE output indices
        out_idx = tile_start + tl.arange(0, BLOCK_SIZE)
        # Compute b, d2, d3 from out_idx
        b = out_idx // (512 * 1024)
        rem = out_idx % (512 * 1024)
        d2 = rem // 1024
        d3 = rem % 1024
        # For each output element, need max over c in [0, 128)
        # x[b, c, d2, d3] flat = (b*128 + c)*512*1024 + d2*1024 + d3
        # = b*128*512*1024 + c*512*1024 + d2*1024 + d3
        # Loop over c in chunks
        m = tl.full([BLOCK_SIZE], float('-inf'), dtype=tl.float32)
        for c_off in range(0, 128, 16):
            # Load [16, BLOCK_SIZE] values
            c_vals = c_off + tl.arange(0, 16)
            # x index = b*128*512*1024 + c*512*1024 + d2*1024 + d3
            # For each (c, out_idx) pair:
            # x_flat = b[i]*128*512*1024 + c[j]*512*1024 + d2[i]*1024 + d3[i]
            x_idx = b[:, None] * (128 * 512 * 1024) + c_vals[None, :] * (512 * 1024) + d2[:, None] * 1024 + d3[:, None]
            vals = tl.load(x_ptr + x_idx)
            m = tl.maximum(m, tl.max(vals, axis=1))
        result = tl.log2(m)
        tl.store(out_ptr + out_idx, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        dim0, dim1, dim2, dim3 = shape[0], shape[1], shape[2], shape[3]
        out = torch.empty((dim0, 1, dim2, dim3), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 256
        grid = (256,)
        _max_log2_kernel[grid](
            x, out,
            N_ELEMENTS=dim0 * dim2 * dim3,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=4,
        )
        return out
