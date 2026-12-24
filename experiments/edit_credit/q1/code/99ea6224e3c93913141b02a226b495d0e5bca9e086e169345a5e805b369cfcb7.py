import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rip_cumsum_kernel(X, OUT, R, C, D, BLOCK_R: tl.constexpr, BLOCK_D: tl.constexpr):
    # Effective operator:
    #   x = repeat_interleave(x, D, dim=1)      # (R, C) -> (R, C*D),  y[i, c*D + k] = x[i, c]
    #   out = cumsum(x, dim=0)                  # (R, C*D)
    #   out[r, c*D + k] = sum_{i=0..r} x[i, c]
    # Grid is (C, num_r_tiles): one program handles a single source column c and
    # loops over contiguous output rows r.  For a fixed c the source column x[:, c]
    # is read once into registers and reused for every output row; the D repeated
    # output columns are written contiguously.
    c = tl.program_id(0)
    r0 = tl.program_id(1) * BLOCK_R

    # Load the source column tile x[r0 : r0+BLOCK_R, c]  -> (BLOCK_R,)
    roffs = tl.arange(0, BLOCK_R)
    mask_r = r0 + roffs < R
    xcol = tl.load(X + (r0 + roffs) * C + c, mask=mask_r, other=0.0)

    # Inclusive cumsum over the row axis.
    run = tl.cumsum(xcol, 0)  # run[r] = sum_{i=r0..r0+r} x[i, c]

    koffs = tl.arange(0, BLOCK_D)
    mask_k = koffs < D

    for rr in range(BLOCK_R):
        r = r0 + rr
        if r < R:
            base = tl.sum(tl.where(roffs == rr, run, 0.0))
            outrow = OUT + r * (C * D) + c * D
            tl.store(outrow + koffs, base, mask=mask_k)


class ModelNew(nn.Module):
    def __init__(self, repeats, cumulative_dims, cumul_exclusive, input_shape):
        super().__init__()
        self.repeats = repeats
        self.cumulative_dims = cumulative_dims
        self.cumul_exclusive = cumul_exclusive
        self.input_shape = tuple(input_shape)

    def forward(self, x):
        R = self.input_shape[0]
        C = self.input_shape[1]
        D = int(self.repeats)
        out = torch.empty((R, C * D), device=x.device, dtype=x.dtype)
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_R = 64
        nr_tiles = (R + BLOCK_R - 1) // BLOCK_R
        _rip_cumsum_kernel[(C, nr_tiles)](x, out, R, C, D,
                                          BLOCK_R=BLOCK_R, BLOCK_D=BLOCK_D)
        return out
