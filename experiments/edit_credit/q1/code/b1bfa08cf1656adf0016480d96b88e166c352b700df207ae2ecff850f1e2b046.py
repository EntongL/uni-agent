import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr,
                     D0: tl.constexpr, D1: tl.constexpr, D2: tl.constexpr, D3: tl.constexpr,
                     BLOCK: tl.constexpr):
    # x: [D0, D1, D2, D3] = [64, 128, 512, 1024]
    # out: [D0, 1, D2, D3]
    # out[b, 0, d2, d3] = log2(max_c x[b, c, d2, d3])
    #
    # Total output elements: D0*D2*D3 = 64*512*1024 = 33554432
    # Grid: 256 programs
    # Each program processes BLOCK output elements at a time, strided.
    #
    # For output flat index i:
    #   b = i // (D2*D3)
    #   rem = i % (D2*D3)
    #   d2 = rem // D3
    #   d3 = rem % D3
    #   x[b,c,d2,d3] flat = (b*D1 + c)*D2*D3 + d2*D3 + d3
    #
    # Process BLOCK consecutive output indices. They may span different (b,d2) pairs
    # if BLOCK > D3, but let's keep BLOCK <= D3 so they share (b,d2).
    # Actually with D3=1024 and BLOCK=64, consecutive 64 outputs share (b,d2).

    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total_out = D0 * D2 * D3
    num_tiles = total_out // BLOCK

    for tile_idx in range(pid, num_tiles, num_progs):
        out_start = tile_idx * BLOCK
        # All BLOCK elements share same b, d2 (since BLOCK <= D3 and D3 % BLOCK == 0)
        b = out_start // (D2 * D3)
        rem = out_start % (D2 * D3)
        d2 = rem // D3
        d3_start = rem % D3

        # x[b, c, d2, d3_start + j] for c in [0,D1), j in [0,BLOCK)
        # flat = (b*D1 + c)*D2*D3 + d2*D3 + d3_start + j
        #      = b*D1*D2*D3 + c*D2*D3 + d2*D3 + d3_start + j
        base = b * D1 * D2 * D3 + d2 * D3 + d3_start

        # Reduce over c: for each j in [0,BLOCK), max over c of x[base + c*D2*D3 + j]
        # Do this in a loop over c, loading BLOCK elements each time
        m = tl.full([BLOCK], float('-inf'), dtype=tl.float32)
        for c in range(0, D1):
            vals = tl.load(x_ptr + base + c * D2 * D3 + tl.arange(0, BLOCK))
            m = tl.maximum(m, vals)
        result = tl.log2(m)
        tl.store(out_ptr + out_start + tl.arange(0, BLOCK), result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        dim0, dim1, dim2, dim3 = shape[0], shape[1], shape[2], shape[3]
        out = torch.empty((dim0, 1, dim2, dim3), dtype=x.dtype, device=x.device)
        BLOCK = 64
        grid = (256,)
        _max_log2_kernel[grid](
            x, out,
            D0=dim0, D1=dim1, D2=dim2, D3=dim3,
            BLOCK=BLOCK,
            num_warps=2,
        )
        return out
