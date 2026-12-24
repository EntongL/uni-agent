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
    w = pid % width
    h = pid // width

    # For each plane d in [0, input_dim), check if all batch elements > threshold.
    # argmax over d: first d where the all-condition holds.
    # Use a score array: score[d] = 1 if all_ok else 0. Then argmax = first max.
    d_idx = tl.arange(0, 4)
    d_mask = d_idx < input_dim

    # For each d, load batch values and check all > threshold
    # x[b, d, h, w] offset: (b * input_dim + d) * height * width + h * width + w
    b_idx = tl.arange(0, BLOCK)
    b_mask = b_idx < batch_size

    # Load a 2D block: [BLOCK_batch, 4] where col d gives x[b, d, h, w]
    # offset = (b * input_dim + d) * hw + h * width + w
    #        = b * input_dim * hw + d * hw + h * width + w
    hw = height * width
    offsets = b_idx[:, None] * input_dim * hw + d_idx[None, :] * hw + h * width + w
    mask2d = b_mask[:, None] & d_mask[None, :]
    vals = tl.load(x_ptr + offsets, mask=mask2d, other=float('-inf'))

    # all_ok per d: min over batch axis
    per_d = tl.where(vals > threshold_value, 1, 0)
    all_ok = tl.min(per_d, axis=0)  # shape [4]

    # argmax: first index where all_ok == 1
    # score: all_ok gives 1 at valid positions. We want the first such index.
    # Use: for each d, is it the first? i.e. all_ok[d] == 1 and no earlier d' < d has all_ok[d'] == 1
    # Simpler: negate index weighting. result = sum of d * all_ok * (no earlier match)
    # Easiest: iterate is not allowed on tensors. Use a trick:
    # first_match = min of (d_idx where all_ok==1), or -1 if none.
    # We can compute: candidate = tl.where(all_ok == 1, d_idx, 9999)
    # result = min(candidate) ; if result == 9999 then -1
    candidate = tl.where(all_ok == 1, d_idx, 9999)
    result = tl.min(candidate, axis=0)
    result = tl.where(result == 9999, -1, result)

    tl.store(out_ptr + h * width + w, result.to(tl.int64))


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
