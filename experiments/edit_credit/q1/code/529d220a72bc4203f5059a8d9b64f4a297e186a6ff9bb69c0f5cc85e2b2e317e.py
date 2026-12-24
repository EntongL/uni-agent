import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_normalize_kernel(
    x_ptr, x_out_ptr, y_ptr, y_out_ptr,
    threshold, n_elements, channels, inner, n_groups,
    BLOCK: tl.constexpr,
):
    # Single fused kernel:
    #   1) x_out = x >= threshold  (elementwise, bool)
    #   2) y_out = F.normalize(y)  (p=2, dim=1 -> along the channel dim)
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    # --- part 1: elementwise ge over the flat tensor ---
    for start in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        tl.store(x_out_ptr + offs, x >= threshold, mask=mask)

    # --- part 2: normalize along the channel dim (dim=1) ---
    # Layout (batch, channels, height, width); inner = height*width.
    # For a fixed (batch, h, w) the `channels` values are strided by `inner`.
    for g in range(pid, n_groups, num_progs):
        b = g // inner
        hw = g % inner
        base = b * (channels * inner) + hw
        offs = tl.arange(0, BLOCK)
        cmask = offs < channels
        ptrs = base + offs * inner
        y = tl.load(y_ptr + ptrs, mask=cmask, other=0.0)
        norm = tl.sqrt(tl.sum(y * y))
        tl.store(y_out_ptr + ptrs, y / norm, mask=cmask)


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
        _ge_normalize_kernel[(256,)](
            x, x_out, y, y_out,
            self.threshold, n_elements, channels, inner, n_groups,
            BLOCK=BLOCK,
        )
        return x_out, y_out
