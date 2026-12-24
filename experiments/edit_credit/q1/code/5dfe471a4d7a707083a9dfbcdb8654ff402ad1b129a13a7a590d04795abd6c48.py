import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _reclamp_kernel(x_ptr, y_ptr, n_elements, block_size: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * block_size + tl.arange(0, block_size)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.maximum(x, 0.0)
    tl.store(y_ptr + offs, y, mask=mask)


@triton.jit
def _histc_kernel(y_ptr, out_ptr, n_elements, bins, min_val, max_val, block_size: tl.constexpr):
    # each program handles a slice of y and atomically accumulates into out
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    step = num_progs * block_size
    # local histogram
    bin_idx = tl.arange(0, 128)
    local_hist = tl.zeros((128,), dtype=tl.int32)
    for start in range(pid * block_size, n_elements, step):
        offs = start + tl.arange(0, block_size)
        mask = offs < n_elements
        y = tl.load(y_ptr + offs, mask=mask, other=0.0)
        # map to bin index
        # torch.histc: bin = floor((y - min) / (max - min) * bins), clamped to [0, bins-1]
        # values >= max go to last bin; values < min are excluded (bin < 0)
        scaled = (y - min_val) / (max_val - min_val) * bins
        idx = tl.floor(scaled).to(tl.int32)
        idx = tl.minimum(idx, bins - 1)
        valid = (idx >= 0) & (idx < bins) & mask
        # accumulate into local_hist for bins in [0, 128)
        in_range = valid & (bin_idx < bins)
        # one-hot accumulate
        contrib = tl.where((idx[:, None] == bin_idx[None, :]) & in_range[None, :], 1, 0)
        local_hist += tl.sum(contrib.to(tl.int32), axis=0)
    # atomically add to global output
    out_mask = bin_idx < bins
    tl.atomic_add(out_ptr + bin_idx, local_hist, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, bins, min_bin, max_bin):
        super().__init__()
        self.input_shape = input_shape
        self.bins = bins
        self.min_bin = min_bin
        self.max_bin = max_bin

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        block_size = 1024
        grid_reclamp = (triton.cdiv(n_elements, block_size),)
        _reclamp_kernel[(grid_reclamp,)](x, y, n_elements, block_size=block_size)
        out = torch.zeros(self.bins, dtype=torch.float32, device=x.device)
        grid_hist = (256,)
        _histc_kernel[(grid_hist,)](y, out, n_elements, self.bins, self.min_bin, self.max_bin, block_size=1024)
        return out
