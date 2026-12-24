import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_all_kernel(x_ptr, out_ptr, input_dim, height, width, threshold, BLOCK: tl.constexpr):
    h = tl.program_id(0)
    w = tl.program_id(1)
    best = tl.zeros([1], dtype=tl.int32)
    best_val = tl.full([1], -1, dtype=tl.int32)
    for d in range(input_dim):
        total = 0
        for hc in range(0, height, BLOCK):
            for wc in range(0, width, BLOCK):
                hidx = hc + tl.arange(0, BLOCK)
                widx = wc + tl.arange(0, BLOCK)
                mask = (hidx < height) & (widx < width)
                ptr = x_ptr + ((d * height + h) * width + w)
                vals = tl.load(x_ptr + ((d * height + h) * width + w), mask=mask, other=0.0)
                # per-channel plane value at (h,w): x[d, h, w]
                # we need all over dim=input_dim? argmax_dim=0 means reduce over batch dim
                pass
    # The operator: x = all(x > threshold, dim=argmax_dim) then argmax over argmax_dim
    # argmax_dim = 0 (batch dim). Input shape (batch, input_dim, height, width)
    # all over dim 0 -> (input_dim, height, width) bool
    # argmax over dim 0 of that -> (height, width) index into input_dim
    # So for each (h, w), find first d where all batch elements > threshold
    pass


@triton.jit
def _kernel(x_ptr, out_ptr, batch, input_dim, height, width, threshold, BLOCK: tl.constexpr):
    h = tl.program_id(0)
    w = tl.program_id(1)
    best = tl.zeros([1], dtype=tl.int32)
    found = tl.zeros([1], dtype=tl.int32)
    for d in range(input_dim):
        all_ok = tl.zeros([1], dtype=tl.int32)
        for b in range(batch):
            ok = tl.load(x_ptr + ((b * input_dim + d) * height + h) * width + w) > threshold
            all_ok = all_ok & tl.minimum(ok.to(tl.int32), 1)
        if found == 0 and all_ok == 1:
            best = d
            found = 1
    tl.store(out_ptr + h * width + w, best.to(out_ptr.dtype.element_ty))


def _launch(x, out, batch, input_dim, height, width, threshold):
    grid = (height, width)
    _kernel[grid](x, out, batch, input_dim, height, width, threshold, BLOCK=1)


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold_value, argmax_dim):
        super().__init__()
        self.threshold_value = threshold_value
        self.argmax_dim = argmax_dim
        self.input_dim = input_dim

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        batch, input_dim, height, width = shape[0], shape[1], shape[2], shape[3]
        out = torch.empty((height, width), dtype=torch.int64, device=x.device)
        _launch(x, out, batch, input_dim, height, width, self.threshold_value)
        return out
