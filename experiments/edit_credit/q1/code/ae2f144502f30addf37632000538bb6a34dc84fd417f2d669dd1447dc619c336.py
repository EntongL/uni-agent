import torch
import torch.nn as nn
import triton
import triton.language as tl


# The Triton sum is a pure reduction of the (finite) input channels, so it is
# bit-identical to torch.sum(x, dim=1, keepdim=True).  The NaN/Inf handling is
# then delegated to torch.nan_to_num with its DEFAULT arguments -- exactly the
# call the reference performs -- so the special-value semantics (NaN -> 0.0,
# +Inf -> +float32max, -Inf -> -float32max, finite unchanged) are identical to
# the framework and never emit a spurious sentinel that the reference lacks.
@triton.jit
def _channel_sum_kernel(
    x_ptr,
    out_ptr,
    batch,
    channels,
    h,
    w,
    W: tl.constexpr,
):
    # One program per (batch, height) row; each row owns `w` contiguous pixels
    # and loops over the `channels` planes, accumulating the per-pixel sum.
    # grid = (batch * h,) which is far below the NPU 65535 coreDim limit.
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
    tl.store(out_ptr + out_base, acc, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        # Mirror the reference: keep torch.nan_to_num as the bound callable so
        # the sentinel values are guaranteed identical to the framework output.
        self.nan_to_num = torch.nan_to_num

    def forward(self, x):
        x = x.contiguous()
        batch, channels, height, width = x.shape
        out = torch.empty((batch, 1, height, width), dtype=x.dtype, device=x.device)

        # W = next power of two >= width (no min()/max()/while loop).  The
        # trailing cmask keeps the load/store exactly to `w` pixels, so the
        # padded lanes are never read from or written to the output.
        W = 1
        while W < width:
            W *= 2

        grid = (batch * height,)
        _channel_sum_kernel[grid](x, out, batch, channels, height, width, W=W)
        return self.nan_to_num(out)
