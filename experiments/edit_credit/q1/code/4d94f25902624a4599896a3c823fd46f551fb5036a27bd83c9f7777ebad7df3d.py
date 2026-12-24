import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_kernel(x_ptr, out_ptr, threshold, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        result = x >= threshold
        tl.store(out_ptr + offs, result, mask=mask)


@triton.jit
def _normalize_kernel(y_ptr, out_ptr, channels, inner, n_groups, BLOCK: tl.constexpr):
    # F.normalize default: p=2, dim=1 -> normalize along the channel dim.
    # Layout (batch, channels, height, width): for a fixed (batch, h, w) the
    # `channels` values live at stride `inner` (= height*width) apart.
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for g in range(pid, n_groups, num_progs):
        # g indexes (batch, h, w); base offset of channel 0 for this group.
        b = g // inner
        hw = g % inner
        base = b * (channels * inner) + hw
        offs = tl.arange(0, BLOCK)
        mask = offs < channels
        ptrs = base + offs * inner
        y = tl.load(y_ptr + ptrs, mask=mask, other=0.0)
        norm = tl.sqrt(tl.sum(y * y))
        tl.store(out_ptr + ptrs, y / norm, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, threshold):
        super().__init__()
        self.threshold = threshold
        self.input_shape = input_shape

    def forward(self, x, y):
        x_out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        y_out = torch.empty_like(y)
        n_elements = x.numel()
        channels = y.shape[1]
        inner = y.shape[2] * y.shape[3]
        n_groups = y.shape[0] * inner
        BLOCK = 1024
        _ge_kernel[(256,)](x, x_out, self.threshold, n_elements, BLOCK=BLOCK)
        _normalize_kernel[(256,)](y, y_out, channels, inner, n_groups, BLOCK=BLOCK)
        return x_out, y_out
