import torch
import triton
import triton.language as tl


@triton.jit
def _reduce_max_kernel(x_ptr, out_ptr, N1: tl.constexpr, N3: tl.constexpr):
    # Each program handles one (batch, d2) pair
    # Reduces over N1 (dim=1) for N3 contiguous elements along dim3
    # x shape: [N0, N1, N2, N3], out shape: [N0, 1, N2, N3]
    # x[b, c, i, j] is at: (b*N1 + c)*N2*N3 + i*N3 + j
    # out[b, 0, i, j] is at: b*N2*N3 + i*N3 + j

    pid = tl.program_id(0)
    # pid encodes (b, i) pair: b = pid // N2, i = pid % N2
    # But N2 is not passed... let's use a different decomposition
    # Actually let's pass N2 as well

    # For now, let's just do: each program handles one output element
    # and loads N1 values to reduce
    # This is simple but slow

    # x[b, c, i, j]: addr = b*N1*N2*N3 + c*N2*N3 + i*N3 + j
    # We need N2 to decompose pid. Let's pass it.


@triton.jit
def _max_log2_v2(x_ptr, out_ptr, N0: tl.constexpr, N1: tl.constexpr, N2: tl.constexpr, N3: tl.constexpr):
    # Grid: N0 * N2 programs (64 * 512 = 32768) - too many
    # Use 256 programs with looping

    pid = tl.program_id(0)
    NUM_PROGS: tl.constexpr = 256

    # Total (b, i) pairs: N0 * N2 = 64 * 512 = 32768
    # Each program handles 32768/256 = 128 pairs
    total_pairs = N0 * N2
    pairs_per_prog = total_pairs // NUM_PROGS

    for p in range(pid * pairs_per_prog, (pid + 1) * pairs_per_prog):
        b = p // N2
        i = p % N2
        # For this (b, i), compute out[b, 0, i, :] = log2(max_c x[b, c, i, :])
        # x[b, c, i, j] at: (b*N1 + c) * N2 * N3 + i * N3 + j
        # out[b, 0, i, j] at: b * N2 * N3 + i * N3 + j

        # Load N1 vectors of N3 elements and reduce
        # Process N3 in tiles of 128
        TILE3: tl.constexpr = 128
        for j0 in range(0, N3, TILE3):
            j = j0 + tl.arange(0, TILE3)
            # Load x[b, :, i, j0:j0+TILE3] as [N1, TILE3]
            # addr[c, k] = (b*N1 + c) * N2 * N3 + i * N3 + j0 + k
            c = tl.arange(0, N1)
            addr = (b * N1 + c)[:, None] * N2 * N3 + i * N3 + j[None, :]
            vals = tl.load(x_ptr + addr)  # [N1, TILE3]
            result = tl.log2(tl.max(vals, axis=0))  # [TILE3]
            tl.store(out_ptr + b * N2 * N3 + i * N3 + j, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        s = x.shape
        out = torch.empty((s[0], 1, s[2], s[3]), device=x.device, dtype=x.dtype)
        grid = (256,)
        _max_log2_v2[grid](x, out, s[0], s[1], s[2], s[3])
        return out
