import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr,
                     D2: tl.constexpr, D3: tl.constexpr,
                     BLOCK_D3: tl.constexpr):
    # x shape: [64, 128, D2, D3] = [64, 128, 512, 1024]
    # out shape: [64, 1, D2, D3]
    # Grid: 256 programs
    # Each program handles a portion of the output.
    # Output flat index: b*D2*D3 + d2*D3 + d3
    # x flat index for x[b,c,d2,d3]: b*128*D2*D3 + c*D2*D3 + d2*D3 + d3
    #
    # Strategy: each program handles a range of d3 for a given (b, d2).
    # Total (b,d2) pairs: 64*512 = 32768
    # Each (b,d2) has D3=1024 output elements.
    # Total work: 32768 * 1024 = 33554432 output elements.
    # With 256 programs, each handles 33554432/256 = 131072 output elements.
    # That's 128 (b,d2) pairs per program.
    #
    # For each (b,d2) pair, for each d3 block of BLOCK_D3:
    #   Load x[b, 0:128, d2, d3_block] -> need to reduce along axis 0
    #   But this is strided: x[b,c,d2,d3] = base + c*D2*D3 + d3
    #   For fixed b,d2,d3_block: addresses are base_d3 + c*D2*D3 for c in [0,128)
    #   This is a strided load with stride D2*D3=524288
    #
    # Alternative: process one d3 at a time, load 128 values with stride D2*D3
    # That's too slow. Let's try a different tiling.
    #
    # Better: for a fixed b, process all d2,d3.
    # x[b] is [128, 512, 1024] = [128, 524288]
    # We want out[b] = [512, 1024] where out[b][d2,d3] = log2(max_c x[b][c,d2,d3])
    #
    # For a fixed b, x[b] is contiguous [128*524288]
    # out[b] is [524288]
    #
    # Let's assign each program a range of b values.
    # 64 b-values / 256 programs -> some programs get 0 or 1 b-values.
    # Better: grid = 64, one program per b-value.
    # But instructions say grid of 256. Let's use 256 and have each handle
    # a subset of d2 for a given b.
    #
    # Actually, let's just use grid=256 and have each program handle
    # a strided set of (b,d2) pairs.

    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    # Total (b,d2) pairs = 64 * 512 = 32768
    # Each program handles 32768/256 = 128 pairs
    pairs_per_prog = (64 * D2) // num_progs

    for i in range(pairs_per_prog):
        pair_idx = pid * pairs_per_prog + i
        b = pair_idx // D2
        d2 = pair_idx % D2

        # For this (b,d2), compute out[b,0,d2,:] = log2(max_c x[b,c,d2,:])
        # x[b,c,d2,d3] flat = (b*128 + c)*D2*D3 + d2*D3 + d3
        # For fixed b,d2: x addr = b*128*D2*D3 + c*D2*D3 + d2*D3 + d3
        #                = (b*128*D2*D3 + d2*D3) + c*D2*D3 + d3
        base = b * 128 * D2 * D3 + d2 * D3

        for d3_off in range(0, D3, BLOCK_D3):
            # For each d3 in [d3_off, d3_off+BLOCK_D3):
            #   max over c in [0,128) of x[base + c*D2*D3 + d3_off + j]
            # Load as [128, BLOCK_D3] with stride D2*D3 along axis 0
            # This might be too large. Let's do it in chunks of c.
            m = tl.full([BLOCK_D3], float('-inf'), dtype=tl.float32)
            for c_off in range(0, 128, 32):
                # Load [32, BLOCK_D3]
                c_idx = c_off + tl.arange(0, 32)
                d3_idx = d3_off + tl.arange(0, BLOCK_D3)
                # Address: base + c*D2*D3 + d3
                addr = base + c_idx[:, None] * D2 * D3 + d3_idx[None, :]
                vals = tl.load(x_ptr + addr)
                m = tl.maximum(m, tl.max(vals, axis=0))
            result = tl.log2(m)
            tl.store(out_ptr + b * D2 * D3 + d2 * D3 + d3_off + tl.arange(0, BLOCK_D3), result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        dim0, dim1, dim2, dim3 = shape[0], shape[1], shape[2], shape[3]
        out = torch.empty((dim0, 1, dim2, dim3), dtype=x.dtype, device=x.device)
        BLOCK_D3 = 32
        grid = (256,)
        _max_log2_kernel[grid](
            x, out,
            D2=dim2, D3=dim3,
            BLOCK_D3=BLOCK_D3,
            num_warps=2,
        )
        return out
