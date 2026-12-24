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
    # Each program handles one row of length N (N must be <= BLOCK).
    # Ranks are computed in column chunks of CBLOCK to keep the pairwise
    # comparison tiles small (avoids local-buffer overflow on large N).
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=float("inf"))

    smaller = tl.zeros((BLOCK,), dtype=tl.int32)
    equal_before = tl.zeros((BLOCK,), dtype=tl.int32)
    for cstart in range(0, N, CBLOCK):
        ccols = cstart + tl.arange(0, CBLOCK)
        cmask = ccols < N
        xc = tl.load(x_ptr + row * N + ccols, mask=cmask, other=float("inf"))
        smaller += tl.sum((x[:, None] > xc[None, :]).to(tl.int32), axis=1)
        equal_before += tl.sum(
            (x[:, None] == xc[None, :]) & (ccols[None, :] < cols[:, None]),
            axis=1,
        ).to(tl.int32)

    rank = smaller + equal_before
    out = arange_start + rank * arange_step
    tl.store(out_ptr + row * N + cols, out, mask=mask)


def _argsort_arange(x, arange_start, arange_end, arange_step):
    shape = x.shape
    last = shape[-1]
    out = torch.empty_like(x)
    BLOCK = triton.next_power_of_2(last)
    CBLOCK = 64
    rows = x.numel() // last
    grid = (rows,)
    _argsort_arange_kernel[grid](
        x, out, last, arange_start, arange_step, BLOCK=BLOCK, CBLOCK=CBLOCK,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, input_dim, arange_start, arange_end, arange_step):
        super(ModelNew, self).__init__()
        self.arange_start = arange_start
        self.arange_end = arange_end
        self.arange_step = arange_step

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _argsort_arange(
            x, self.arange_start, self.arange_end, self.arange_step
        )
