import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_nan_to_num_kernel(
    x_ptr,
    out_ptr,
    batch,
    channels,
    h,
    w,
    n_rows,
    W: tl.constexpr,
):
    # 1D grid: n_chunks = min(16384, n_rows). Each program handles a contiguous
    # strided chunk of spatial rows (one row == one output pixel) and loops
    # over channels for each row.
    n_chunks = tl.num_programs(0)
    r0 = tl.program_id(0)
    step = n_chunks

    ch_stride = h * w
    cols = tl.arange(0, W)
    cmask = cols < w

    for r in range(r0, n_rows, step):
        # decompose linear row index r into (b, h, w0)
        bpid = r // (h * w)
        rem = r % (h * w)
        hpid = rem // w
        w0 = rem % w
        x_base = bpid * channels * h * w + hpid * w + w0
        out_base = bpid * h * w + hpid * w + w0

        acc = tl.zeros([W], dtype=tl.float32)
        for c in range(channels):
            offs = x_base + c * ch_stride + cols
            val = tl.load(x_ptr + offs, mask=cmask, other=0.0)
            # NaN detection without tl.isnan: (val - val) is NaN iff val is
            # NaN, and is exactly 0.0 for any non-NaN val (finite or Inf).
            nan = val - val
            # NaN positions become 0.0 (a non-NaN value); every non-NaN value
            # passes through bit-exactly, so the sum over channels is exact.
            val = tl.where(nan, 0.0, val)
            acc += val

        tl.store(out_ptr + out_base + cols, acc, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch, channels, height, width = x.shape
        out = torch.empty((batch, 1, height, width), dtype=x.dtype, device=x.device)

        W = max(1, min(256, triton.next_power_of_2(width)))
        n_rows = batch * height * width

        # Bounded 1D grid (well under the 65535 program limit).
        n_chunks = min(16384, n_rows)
        grid = (n_chunks,)
        _sum_nan_to_num_kernel[grid](
            x, out, batch, channels, height, width, n_rows,
            W=W,
        )
        return out
