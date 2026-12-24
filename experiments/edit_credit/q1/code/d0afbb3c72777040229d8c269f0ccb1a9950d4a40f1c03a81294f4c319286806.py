import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_gt_where_kernel(
    x_ptr,
    out_ptr,
    threshold,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    is_gt = x > threshold
    # SiLU(x) = x * sigmoid(x) = x / (1 + exp(-x))
    sig = tl.sigmoid(x.to(tl.float32))
    silu_val = x * sig
    res = tl.where(is_gt, silu_val, x)
    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold):
        super().__init__()
        self.input_dim = input_dim
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        # grid sized to cover n_elements with BLOCK_SIZE elements each
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _silu_gt_where_kernel[grid](
            x, out, float(self.threshold), n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
