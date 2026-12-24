import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_hist_kernel(X, H, bins, min_v, max_v, n_elements,
                       BLOCK_SIZE: tl.constexpr, PAD: tl.constexpr):
    """Histogram of max(X, 0) into H (float32, length `bins`), matching torch.histc.

    Negatives are clamped to 0, so every valid value lands in a real bin (idx
    in [0, bins-1]) and no index clamping is needed. Each program accumulates
    its slice of elements into a local register buffer of shape [PAD] (power of
    two, >= bins) via a 2D one-hot, then atomically adds the first `bins`
    counters (padding zeroed) into H.
    """
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)

    counts = tl.zeros((PAD,), dtype=tl.float32)

    per = (n_elements + nprogs - 1) // nprogs
    start = pid * per
    end = tl.minimum(start + per, n_elements)

    scale = bins / (max_v - min_v)
    binrow = tl.arange(0, PAD)

    for off0 in range(start, end, BLOCK_SIZE):
        offs = off0 + tl.arange(0, BLOCK_SIZE)
        mask = offs < end
        x = tl.load(X + offs, mask=mask, other=0.0)
        y = tl.maximum(x, 0.0)  # replace negatives with 0
        idx = tl.floor((y - min_v) * scale).to(tl.int32)
        onehot = (binrow[None, :] == idx[:, None]).to(tl.float32)
        counts += tl.sum(onehot, axis=0)

    final = tl.where(binrow < bins, counts, 0.0)
    tl.atomic_add(H + tl.arange(0, bins), final)


class ModelNew(nn.Module):
    def __init__(self, input_shape, bins, min_bin, max_bin):
        super().__init__()
        self.input_shape = input_shape
        self.bins = bins
        self.min_bin = min_bin
        self.max_bin = max_bin

    def forward(self, x):
        n_elements = x.numel()
        h = torch.zeros(self.bins, dtype=torch.float32, device=x.device)
        if n_elements > 0:
            bins = int(self.bins)
            BLOCK = 1024
            PAD = triton.next_power_of_2(bins)
            max_per_program = triton.cdiv(n_elements, BLOCK)
            grid = min(max(1, triton.cdiv(max_per_program, 256)), 256)
            _clamp_hist_kernel[(grid,)](
                x, h, bins, self.min_bin, self.max_bin, n_elements,
                BLOCK_SIZE=BLOCK, PAD=PAD,
            )
        return h
