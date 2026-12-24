import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_argmax_kernel(
    x_ptr, out_ptr,
    batch_size, input_dim, height, width, threshold_value,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # out shape: (height, width). Each element (h, w) is argmax over input_dim
    # of the boolean: all(batch) x[b, d, h, w] > threshold.
    # x layout: (batch_size, input_dim, height, width)
    # For a given (h, w): for each d in [0, input_dim), check all b in [0, batch_size) x[b,d,h,w] > thr.
    # argmax over d: first d where the all-condition holds.

    w = pid % width
    h = pid // width

    # For each plane d, compute whether all batch elements > threshold
    # We need argmax over d of (all_b x[b,d,h,w] > thr)
    # input_dim is small (3), so loop over d
    best = tl.full([1], -1, dtype=tl.int32)
    for d in range(input_dim):
        # load all batch_size values at (b, d, h, w)
        # batch_size can be large (16), use a block
        b_idx = tl.arange(0, BLOCK)
        mask = b_idx < batch_size
        # x[b, d, h, w] = x_ptr[(b * input_dim + d) * height + h] * width + w
        vals = tl.load(x_ptr + (b_idx * input_dim + d) * height * width + h * width + w,
                       mask=mask, other=float('-inf'))
        all_ok = tl.min(tl.where(vals > threshold_value, 1, 0), axis=0) == 1
        if all_ok:
            if best == -1:
                best = d
    tl.store(out_ptr + h * width + w, best.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold_value, argmax_dim):
        super().__init__()
        self.input_dim = input_dim
        self.threshold_value = threshold_value
        self.argmax_dim = argmax_dim

    def forward(self, x):
        batch_size = x.shape[0]
        input_dim = x.shape[1]
        height = x.shape[2]
        width = x.shape[3]
        out = torch.empty((height, width), device=x.device, dtype=torch.int64)
        grid = (height * width,)
        _all_argmax_kernel[grid](
            x, out,
            batch_size, input_dim, height, width, self.threshold_value,
            BLOCK=32,
        )
        return out
