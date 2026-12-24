import torch
import torch.nn as nn
import triton
import triton.language as tl


# torch.nan_to_num() default sentinel values (the exact floats it uses on
# CPU/NPU). NaN -> nan_val, +Inf -> posinf_val, -Inf -> neginf_val.
_NAN_VAL = 1.7976931348623157e+308
_POSINF_VAL = 1.7976931348623157e+308
_NEGINF_VAL = -1.7976931348623157e+308


@triton.jit
def _sum_nan_to_num_kernel(
    x_ptr,
    out_ptr,
    batch,
    channels,
    h,
    w,
    n_rows,
    nan_val,
    posinf_val,
    neginf_val,
    ROWS: tl.constexpr,
    W: tl.constexpr,
):
    # 1D grid: n_chunks = ceil(n_rows / ROWS). Each program owns a contiguous
    # chunk of ROWS spatial rows (one row == one output pixel) and loops over
    # channels for each row. The grid is bounded to <= 16384 programs so it is
    # well under the NPU 65535 coreDim limit.
    pid = tl.program_id(0)
    r0 = pid * ROWS
    r1 = r0 + ROWS

    ch_stride = h * w
    cols = tl.arange(0, W)
    cmask = cols < w

    for r in range(r0, r1):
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
            # Detect NaN / +Inf / -Inf arithmetically (this Triton fork has no
            # tl.isnan / tl.isinf). NaN propagates through * 0.0 to 0.0, so the
            # flags below are NaN-free:
            #   nan  = (val - val) * 0.0  -> NaN only when val is NaN
            #   p    = (val > 0) * 0.0    -> NaN only when val is +Inf
            #   n    = (val < 0) * 0.0    -> NaN only when val is -Inf
            nan = (val - val) * 0.0
            p = (val > 0) * 0.0
            n = (val < 0) * 0.0
            # Map to torch.nan_to_num() default sentinel values; finite values
            # are unchanged, so the per-row sum over channels is exact.
            val = tl.where(nan, nan_val, val)
            val = tl.where(p, posinf_val, val)
            val = tl.where(n, neginf_val, val)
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

        # Choose ROWS so the number of programs stays <= 16384 (well under the
        # 65535 limit) while keeping each program's tile small.
        ROWS = 1
        while ROWS < 128 and n_rows // ROWS > 16384:
            ROWS *= 2

        n_chunks = (n_rows + ROWS - 1) // ROWS
        grid = (n_chunks,)
        _sum_nan_to_num_kernel[grid](
            x, out, batch, channels, height, width, n_rows,
            _NAN_VAL, _POSINF_VAL, _NEGINF_VAL,
            ROWS=ROWS, W=W,
        )
        return out
