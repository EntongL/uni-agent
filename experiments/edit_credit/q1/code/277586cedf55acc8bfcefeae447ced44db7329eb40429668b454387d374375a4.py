import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _masked_silu_kernel(x_ptr, out_ptr, n_elements, threshold, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offsets = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_offsets < n_elements
    x = tl.load(x_ptr + block_offsets, mask=block_mask)
    mask_gt = x > threshold
    # SiLU(x) = x * sigmoid(x) = x / (1 + exp(-x))
    sig = tl.sigmoid(x)
    silu = x * sig
    out = tl.where(mask_gt, silu, x)
    tl.store(out_ptr + block_offsets, out, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        out = torch.empty_like(x)
        x_flat = x.reshape(-1)
        n_elements = x_flat.numel()
        threshold = self.threshold
        if isinstance(threshold, torch.Tensor):
            threshold_val = float(threshold.item())
        else:
            threshold_val = float(threshold)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _masked_silu_kernel[grid](x_flat, out.view(-1), n_elements, threshold_val, BLOCK_SIZE=BLOCK_SIZE)
        return out.view_as(x)
