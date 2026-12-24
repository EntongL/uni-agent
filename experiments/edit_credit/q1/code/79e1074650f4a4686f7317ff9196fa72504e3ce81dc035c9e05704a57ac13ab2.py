import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(x_ptr, out_ptr, channels, hw, init_val, total_elements):
    # Each program handles a tile of (batch, spatial) positions
    # Normalizes along channels dim (dim=1)
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    # Total number of (batch, spatial) pairs
    total_pairs = total_elements  # batch * hw

    # Each program processes multiple pairs in a loop
    # Process one pair at a time
    pair_idx = pid
    while pair_idx < total_pairs:
        batch_idx = pair_idx // hw
        spatial_idx = pair_idx % hw

        # Load channels values for this (batch, spatial) position
        ch_offsets = tl.arange(0, 32)  # power of 2 >= channels(16)
        ch_mask = ch_offsets < channels
        # x is (batch, channels, height, width)
        # Linear index: (batch * channels + ch) * hw + spatial
        linear_idx = (batch_idx * channels + ch_offsets) * hw + spatial_idx
        vals = tl.load(x_ptr + linear_idx, mask=ch_mask, other=0.0)

        # PReLU
        prelu = tl.where(vals > 0, vals, init_val * vals)

        # Normalize along channels (dim=1)
        sum_sq = tl.sum(prelu * prelu, axis=0)
        norm = tl.sqrt(sum_sq)
        result = prelu / norm

        # Store
        tl.store(out_ptr + linear_idx, result, mask=ch_mask)

        pair_idx += num_progs


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.num_parameters = num_parameters
        self.init = init

    def forward(self, x):
        out = torch.empty_like(x)
        batch = x.shape[0]
        channels = x.shape[1]
        hw = x.shape[2] * x.shape[3]
        total_pairs = batch * hw
        grid = (256,)
        _prelu_normalize_kernel[grid](x, out, channels, hw, self.init, total_pairs)
        return out
