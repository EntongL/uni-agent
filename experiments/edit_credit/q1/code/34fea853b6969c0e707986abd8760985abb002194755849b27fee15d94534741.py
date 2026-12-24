import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _histc_kernel(x_ptr, out_ptr, numel, bins, min_bin, max_bin,
                  BLOCK: tl.constexpr):
    # Each program handles a chunk of the flattened input and accumulates
    # a local histogram, then atomically adds into the global output.
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    # local histogram
    hist = tl.zeros((bins,), dtype=tl.int32)

    # bin width
    bin_width = (max_bin - min_bin) / bins

    # iterate over elements in strides of num_progs * BLOCK
    base = pid * BLOCK
    step = num_progs * BLOCK
    for off in range(base, numel, step):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < numel
        vals = tl.load(x_ptr + idx, mask=mask, other=0.0)
        vals = tl.maximum(vals, 0.0)
        # compute bin index
        bin_idx = tl.floor((vals - min_bin) / bin_width).to(tl.int32)
        bin_idx = tl.minimum(bin_idx, bins - 1)
        bin_idx = tl.maximum(bin_idx, 0)
        # accumulate into local hist via one-hot scatter
        one_hot = tl.zeros((BLOCK, bins), dtype=tl.int32)
        one_hot = tl.where(tl.arange(0, bins)[None, :] == bin_idx[:, None], 1, 0)
        hist += tl.sum(one_hot, axis=0)

    # atomic add into global output
    tl.atomic_add(out_ptr + tl.arange(0, bins), hist)


class ModelNew(nn.Module):
    def __init__(self, input_shape, bins, min_bin, max_bin):
        super().__init__()
        self.bins = bins
        self.min_bin = min_bin
        self.max_bin = max_bin

    def forward(self, x):
        numel = x.numel()
        out = torch.zeros(self.bins, dtype=torch.float32, device=x.device)
        BLOCK = 1024
        grid = (min(256, (numel + BLOCK - 1) // BLOCK),)
        _histc_kernel[grid](
            x, out, numel, self.bins, self.min_bin, self.max_bin,
            BLOCK=BLOCK,
        )
        return out
