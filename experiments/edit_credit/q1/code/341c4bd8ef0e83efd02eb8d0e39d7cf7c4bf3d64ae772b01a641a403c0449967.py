import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_argmax_kernel(
    x_ptr, out_ptr,
    batch, height, width, threshold, input_dim,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr, BLOCK_B: tl.constexpr,
):
    # x shape: (batch, input_dim, height, width)
    # Step 1: torch.all(x > threshold, dim=0) -> shape (input_dim, height, width)
    #   For each (c, h, w): True if ALL b in [0,batch) have x[b,c,h,w] > threshold
    # Step 2: torch.argmax(step1.float(), dim=0) -> shape (height, width)
    #   For each (h, w): first c in [0, input_dim) where step1[c,h,w] is True, else 0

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

    # For each channel c, compute all_batch[c, h, w] = 1 if all b: x[b,c,h,w] > threshold
    # Then result[h, w] = first c where all_batch[c, h, w] == 1, else 0

    # We'll compute the "all over batch" for each channel, then argmax over channels.
    # Since input_dim is small (3), we can loop over channels.
    # For each channel, we need to check all batch elements.

    # Initialize: channel_all[c] for each c - but we process channels one at a time.
    # result = first channel index where all batch elements exceed threshold
    result = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.int32)
    found = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.int32)

    for c in range(input_dim):
        # Check if ALL batch elements exceed threshold for this channel at (h, w)
        # Loop over batch in blocks of BLOCK_B
        all_above = tl.full((BLOCK_H, BLOCK_W), 1, dtype=tl.int32)
        for b_start in range(0, batch, BLOCK_B):
            b_off = b_start + tl.arange(0, BLOCK_B)
            b_mask = b_off < batch
            # x[b, c, h, w]: offset = (b * input_dim + c) * height * width + h * width + w
            # Load a 3D block: (BLOCK_B, BLOCK_H, BLOCK_W)
            # We'll do this as a loop over BLOCK_B to keep memory manageable
            for bi in range(BLOCK_B):
                b_idx = b_start + bi
                if b_idx < batch:
                    ptrs = x_ptr + (b_idx * input_dim + c) * height * width + h_off[:, None] * width + w_off[None, :]
                    vals = tl.load(ptrs, mask=mask2d, other=0.0)
                    above = (vals > threshold).to(tl.int32)
                    all_above = all_above * above

        # Where not yet found and all_above for this channel, set result to c
        update = (found == 0) & (all_above == 1) & mask2d
        result = tl.where(update, c, result)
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
        BLOCK_B = 16
        grid = (height // BLOCK_H, width // BLOCK_W)
        _all_argmax_kernel[grid](
            x, out,
            batch, height, width, self.threshold_value, input_dim,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, BLOCK_B=BLOCK_B,
            num_warps=4,
        )
        return out
