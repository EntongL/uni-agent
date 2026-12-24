import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, y_ptr,
                     R, S, D, C,
                     NCHUNK,
                     CHUNK,
                     BLOCK_S: tl.constexpr,
                     BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    r = 0
    s = 0
    d = 0
    for i in range(0, NCHUNK, nprog):
        if i == pid:
            # decode chunk index into (r, s, d)
            rem = i % (S * D)
            d = rem % D
            s = (rem // D) % S
            r = i // (S * D)

            offs_s = tl.arange(0, BLOCK_S)
            offs_c = tl.arange(0, BLOCK_C)
            mask_s = offs_s < S
            mask_c = offs_c < C

            base = x_ptr + r * R * S * C + s * C
            x = tl.load(base + offs_s[:, None] * C + offs_c[None, :],
                        mask=mask_s[:, None] & mask_c[None, :],
                        other=float("-inf"))
            m = tl.max(x, axis=0)
            y = tl.log2(m)

            ybase = y_ptr + r * R * S * C + s * C
            tl.store(ybase + offs_c, y, mask=mask_c)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        R, C, S, D = x.shape
        out = torch.empty((R, 1, S, D), dtype=x.dtype, device=x.device)
        CHUNK = 16
        NCHUNK = (R * S * D + CHUNK - 1) // CHUNK
        grid = min(NCHUNK, 256)
        BLOCK_S = min(triton.next_power_of_2(S), 64)
        BLOCK_C = triton.next_power_of_2(C)
        _max_log2_kernel[(grid,)](x, out, R, S, D, C,
                                  NCHUNK, CHUNK,
                                  BLOCK_S=BLOCK_S, BLOCK_C=BLOCK_C)
        return out
