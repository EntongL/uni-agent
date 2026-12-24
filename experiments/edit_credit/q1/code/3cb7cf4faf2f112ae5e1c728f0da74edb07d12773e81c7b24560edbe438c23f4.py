import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hist_kernel(x_ptr, out_ptr, n_elements,
                 BINS: tl.constexpr, MIN_VAL: tl.constexpr, MAX_VAL: tl.constexpr,
                 BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    # deterministic bin index per element == number of bin edges below the value
    edges = (MIN_VAL + tl.arange(0, BINS) * (MAX_VAL - MIN_VAL) / BINS)  # [BINS]

    # one-hot scatter plane: [BINS, BLOCK]
    plane = tl.zeros((BINS, BLOCK_SIZE), dtype=tl.int32)
    for base in range(0, n_elements, BLOCK_SIZE):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        v = tl.maximum(tl.load(x_ptr + offs, mask=mask, other=0.0), 0.0)  # [B]
        below = v[:, None] > edges[None, :]                                # [B, BINS]
        idx = tl.sum(below.to(tl.int32), axis=1)                           # [B]
        onehot = (idx[:, None] == tl.arange(0, BINS)[None, :]) & mask[:, None]  # [B, BINS]
        plane += tl.trans(onehot.to(tl.int32))                             # [BINS, B]

    counts = tl.sum(plane, axis=1)  # [BINS]
    tl.store(out_ptr + tl.arange(0, BINS), counts.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_shape, bins, min_bin, max_bin):
        super().__init__()
        self.input_shape = input_shape
        self.bins = bins
        self.min_bin = min_bin
        self.max_bin = max_bin

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.empty(self.bins, device=x.device, dtype=torch.float32)
        BLOCK = 512
        grid = (256,)
        _hist_kernel[grid](x, out, n_elements,
                           BINS=self.bins, MIN_VAL=self.min_bin, MAX_VAL=self.max_bin,
                           BLOCK_SIZE=BLOCK)
        return out
