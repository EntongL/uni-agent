import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_where_silu_kernel(X_ptr, OUT_ptr, threshold, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask_idx = offsets < n_elements
    x = tl.load(X_ptr + offsets, mask=mask_idx)
    # SiLU(x) = x * sigmoid(x) = x / (1 + exp(-x))
    sigmoid_x = 1.0 / (1.0 + tl.exp(-x))
    silu_x = x * sigmoid_x
    gt_mask = x > threshold
    result = tl.where(gt_mask, silu_x, x)
    tl.store(OUT_ptr + offsets, result, mask=mask_idx)


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        x_shape = x.shape
        x_flat = x.reshape(-1)
        n_elements = x_flat.numel()
        out = torch.empty_like(x_flat)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _gt_where_silu_kernel[grid](x_flat, out, self.threshold, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(x_shape)
