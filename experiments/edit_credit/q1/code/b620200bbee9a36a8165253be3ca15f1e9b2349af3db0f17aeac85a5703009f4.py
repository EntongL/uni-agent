import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, N0: tl.constexpr, N1: tl.constexpr, N2: tl.constexpr, N3: tl.constexpr):
    # Grid: 256 programs
    # Each program handles a chunk of output elements
    # Output shape: [N0, 1, N2, N3]
    # For each output[b, 0, i, j] = log2(max over c of x[b, c, i, j])

    pid = tl.program_id(0)
    NUM_PROGS: tl.constexpr = 256

    # Total output elements
    total = N0 * N2 * N3
    # Each program handles total/NUM_PROGS elements
    # Process in small tiles
    TILE: tl.constexpr = 4
    REDUCE_TILE: tl.constexpr = 32

    # Stride: program pid handles elements [pid*stride, (pid+1)*stride)
    # where stride = total / NUM_PROGS
    stride = total // NUM_PROGS
    lo = pid * stride
    hi = lo + stride

    for base_out in range(lo, hi, TILE):
        # Output linear indices
        oidx = base_out + tl.arange(0, TILE)
        # Decompose: b = oidx // (N2*N3), rem = oidx % (N2*N3), i = rem // N3, j = rem % N3
        b = oidx // (N2 * N3)
        rem = oidx % (N2 * N3)
        i = rem // N3
        j = rem % N3

        # For each output element, reduce over N1 dimension
        # x[b, c, i, j] at address: b*N1*N2*N3 + c*N2*N3 + i*N3 + j
        # Load in chunks of REDUCE_TILE along c
        max_val = tl.full([TILE], float('-inf'), dtype=tl.float32)
        for c0 in range(0, N1, REDUCE_TILE):
            c = c0 + tl.arange(0, REDUCE_TILE)
            # 2D load: [REDUCE_TILE, TILE]
            addr = (b[None, :] * N1 * N2 * N3 +
                    c[:, None] * N2 * N3 +
                    i[None, :] * N3 +
                    j[None, :])
            vals = tl.load(x_ptr + addr)
            max_val = tl.maximum(max_val, tl.max(vals, axis=0))

        result = tl.log2(max_val)

        # Store output: out[b, 0, i, j] at address b*N2*N3 + i*N3 + j
        out_addr = b * N2 * N3 + i * N3 + j
        tl.store(out_ptr + out_addr, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        s = x.shape
        out = torch.empty((s[0], 1, s[2], s[3]), device=x.device, dtype=x.dtype)
        grid = (256,)
        _max_log2_kernel[grid](x, out, s[0], s[1], s[2], s[3])
        return out
