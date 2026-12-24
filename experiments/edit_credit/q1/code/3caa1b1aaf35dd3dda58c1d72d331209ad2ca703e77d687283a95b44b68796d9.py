import torch
import torch.nn as nn
import triton
import triton.language as tl


# torch.nan_to_num() with its default arguments, reproduced inside the kernel.
# On this stack (torch 2.9.0) the defaults are: NaN -> 0.0, +Inf -> +float32max,
# -Inf -> -float32max, and every finite value unchanged.  A reference sum over
# the finite channels is always finite, so only the "finite -> identity" path is
# ever taken at runtime; the NaN/Inf branches keep the sentinel semantics exact
# should the input ever contain them.
_FMAX32 = 3.4028234663852886e+38  # float32 max, exact in double
_FMIN32 = -3.4028234663852886e+38  # float32 min, exact in double


@triton.jit
def _channel_sum_nan_to_num_kernel(
    x_ptr,
    out_ptr,
    batch,
    channels,
    h,
    w,
    fmax,
    fmin,
    W: tl.constexpr,
):
    # One program per (batch, height) row.  Each row owns `w` contiguous
    # pixels and loops over the `channels` planes, accumulating the per-pixel
    # sum.  grid = (batch * h,), far below the NPU 65535 coreDim limit.
    pid = tl.program_id(0)
    bpid = pid // h
    hpid = pid % h

    cols = tl.arange(0, W)
    cmask = cols < w
    ch_stride = h * w
    x_base = bpid * channels * ch_stride + hpid * w + cols
    out_base = bpid * h * w + hpid * w + cols

    acc = tl.zeros([W], dtype=tl.float32)
    for c in range(channels):
        val = tl.load(x_ptr + x_base + c * ch_stride, mask=cmask, other=0.0)
        acc += val

    # torch.nan_to_num(acc) default semantics via float32 bit inspection.
    bits = acc.to(tl.int32, bitcast=True)
    finite = (bits & 0x7FFFFFFF) < 0x7F800000
    posinf = bits == 0x7F800000
    neginf = bits == 0xFF800000
    res = tl.where(finite, acc, 0.0)
    res = tl.where(posinf, fmax, res)
    res = tl.where(neginf, fmin, res)

    tl.store(out_ptr + out_base, res, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch, channels, height, width = x.shape
        out = torch.empty((batch, 1, height, width), dtype=x.dtype, device=x.device)

        # W = smallest power of two >= width, from the runtime width using only
        # shifts and multiplication (no while / max / min).  cmask keeps the
        # load/store exactly to `w` pixels, so padded lanes are never touched.
        W = 1
        e = (width - 1).bit_length()
        W = 1 << e

        grid = (batch * height,)
        _channel_sum_nan_to_num_kernel[grid](
            x, out, batch, channels, height, width, _FMAX32, _FMIN32, W=W
        )
        return out
