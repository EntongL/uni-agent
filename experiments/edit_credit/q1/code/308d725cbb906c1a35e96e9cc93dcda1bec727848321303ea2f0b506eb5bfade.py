import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _histc_kernel(x_ptr, out_ptr, n_elements, bins, min_val, max_val,
                  BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # per-program local histogram
    local = tl.zeros((bins,), dtype=tl.int32)
    bin_width = (max_val - min_val) / bins
    # loop over tiles of the flattened input
    for start in range(0, n_elements, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        vals = tl.load(x_ptr + offs, mask=mask, other=0.0)
        vals = tl.maximum(vals, 0.0)
        # bin index
        idx = ((vals - min_val) / bin_width).to(tl.int32)
        idx = tl.minimum(tl.maximum(idx, 0), bins - 1)
        # accumulate into local histogram via one-hot scatter
        onehot = tl.where(tl.arange(0, bins)[None, :] == idx[:, None], 1, 0)
        local += tl.sum(onehot, axis=0).to(tl.int32)
    # atomic add into global output
    tl.atomic_add(out_ptr + tl.arange(0, bins), local)


class ModelNew(nn.Module):
    def __init__(self, input_shape, bins, min_bin, max_bin):
        super().__init__()
        self.input_shape = input_shape
        self.bins = bins
        self.min_bin = min_bin
        self.max_bin = max_bin

    def forward(self, x):
        out = torch.zeros(self.bins, dtype=torch.int64, device=x.device)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _histc_kernel[grid](
            x, out, n_elements, self.bins, self.min_bin, self.max_bin,
            BLOCK=BLOCK,
        )
        return out
