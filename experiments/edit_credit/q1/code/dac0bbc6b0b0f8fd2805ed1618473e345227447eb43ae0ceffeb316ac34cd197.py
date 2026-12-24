import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_argmax_kernel(
    x_ptr, out_ptr,
    batch, height, width, threshold, input_dim,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    # Each program handles a tile of (BLOCK_H x BLOCK_W) in the (height, width) plane.
    # For each (h, w) in the tile, find the first b in [0, batch) such that
    # for all c in [0, input_dim): x[b, c, h, w] > threshold.
    # torch.argmax returns the first occurrence of the max value.
    # The boolean mask is 1 where all channels exceed threshold, 0 otherwise.
    # argmax of that mask = first index where mask is 1, or 0 if all zeros.

    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)

    h0 = pid_h * BLOCK_H
    w0 = pid_w * BLOCK_W

    h_off = h0 + tl.arange(0, BLOCK_H)
    w_off = w0 + tl.arange(0, BLOCK_W)

    # mask for bounds
    h_mask = h_off < height
    w_mask = w_off < width
    mask2d = h_mask[:, None] & w_mask[None, :]

    # result[h, w] = first b where all_c x[b, c, h, w] > threshold
    # Initialize result to 0 (argmax of all-zeros is 0)
    result = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.int32)

    # found = 0 means not found yet
    found = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.int32)

    for b in range(batch):
        # For this b, check all input_dim channels
        # Start with all_above = 1 for every element
        all_above = tl.full((BLOCK_H, BLOCK_W), 1, dtype=tl.int32)
        for c in range(input_dim):
            # x[b, c, h, w]: offset = (b * input_dim + c) * height * width + h * width + w
            ptrs = x_ptr + (b * input_dim + c) * height * width + h_off[:, None] * width + w_off[None, :]
            vals = tl.load(ptrs, mask=mask2d, other=0.0)
            above = (vals > threshold).to(tl.int32)
            all_above = all_above * above

        # Where not yet found and all_above, set result to b and mark found
        update = (found == 0) & (all_above == 1) & mask2d
        result = tl.where(update, b, result)
        found = found | update.to(tl.int32)

    tl.store(out_ptr + h_off[:, None] * width + w_off[None, :], result, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold_value, argmax_dim):
        super().__init__()
        self.threshold_value = threshold_value
        self.argmax_dim = argmax_dim
        self.input_dim = input_dim

    def forward(self, x):
        batch, input_dim, height, width = x.shape
        out = torch.empty((height, width), dtype=torch.int64, device=x.device)
        BLOCK_H = 32
        BLOCK_W = 32
        grid = (height // BLOCK_H, width // BLOCK_W)
        _all_argmax_kernel[grid](
            x, out,
            batch, height, width, self.threshold_value, input_dim,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
            num_warps=4,
        )
        return out
