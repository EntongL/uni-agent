import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_arange_kernel(
    x_ptr,
    out_ptr,
    N,
    arange_start,
    arange_step,
    BLOCK: tl.constexpr,
    CBLOCK: tl.constexpr,
):
    # Each program handles one row of length N (N <= BLOCK).
    # The reference computes out[r] = arange[ argsort(x)[r] ], i.e. a gather
    # of the arange sequence by the stable ascending argsort order.  We build
    # that by scattering: element i is written to its sorted position rank[i],
    # where rank[i] = #j with x[j] < x[i] + #j with x[j] == x[i] and j < i.
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=float("inf"))

    smaller = tl.zeros((BLOCK,), dtype=tl.int32)
    equal_before = tl.zeros((BLOCK,), dtype=tl.int32)
    # Compare against column chunks of CBLOCK to keep the pairwise tiles small
    # (avoids the Ascend local-buffer overflow from one large 128x128 tile).
    for cstart in range(0, N, CBLOCK):
        ccols = cstart + tl.arange(0, CBLOCK)
        cmask = ccols < N
        xc = tl.load(x_ptr + row * N + ccols, mask=cmask, other=float("inf"))
        smaller += tl.sum((x[:, None] < xc[None, :]).to(tl.int32), axis=1)
        equal_before += tl.sum(
            (x[:, None] == xc[None, :]) & (ccols[None, :] < cols[:, None]),
            axis=1,
        ).to(tl.int32)

    rank = smaller + equal_before
    vals = arange_start + cols * arange_step
    # Scatter: out[rank[i]] = arange value at original index i.
    tl.store(out_ptr + row * N + rank, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, arange_start, arange_end, arange_step):
        super().__init__()
        self.input_dim = input_dim
        self.arange_start = arange_start
        self.arange_end = arange_end
        self.arange_step = arange_step

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        last = shape[-1]
        x2d = x.reshape(-1, last)
        rows = x2d.shape[0]
        out = torch.empty_like(x2d)
        BLOCK = triton.next_power_of_2(last)
        CBLOCK = 64
        grid = (rows,)
        _argsort_arange_kernel[grid](
            x2d,
            out,
            last,
            self.arange_start,
            self.arange_step,
            BLOCK=BLOCK,
            CBLOCK=CBLOCK,
            num_warps=4,
        )
        return out.reshape(shape)
