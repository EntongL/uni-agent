import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_where_silu_kernel(X, OUT, THRESHOLD, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    thr = tl.load(THRESHOLD)
    gt_mask = x > thr
    silu_x = x / (1.0 + tl.exp(-x))
    result = tl.where(gt_mask, silu_x, x)
    tl.store(OUT + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold):
        super().__init__()
        self.input_dim = input_dim
        self.threshold = threshold

    def forward(self, x):
        threshold_tensor = torch.full((1,), self.threshold, device=x.device, dtype=x.dtype)
        out = torch.empty_like(x)
        x_flat = x.reshape(-1)
        out_flat = out.reshape(-1)
        n_elements = x_flat.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _gt_where_silu_kernel[grid](x_flat, out_flat, threshold_tensor, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
