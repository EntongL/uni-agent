import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    x_ptr, out_ptr, mean_ptr,
    batch, channels, height, width,
    BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // channels
    c = pid % channels

    hw_base = x_ptr + (b * channels + c) * height * width
    acc = tl.zeros((BLOCK_HW,), dtype=x_ptr.dtype.element_ty)
    count = 0
    for hw0 in range(0, height * width, BLOCK_HW):
        hw_off = hw0 + tl.arange(0, BLOCK_HW)
        mask = hw_off < height * width
        vals = tl.load(hw_base + hw_off, mask=mask, other=0.0)
        acc += vals
        count += tl.sum(mask.to(x_ptr.dtype.element_ty))
    mean_val = acc / count
    out_off = b * channels + c
    tl.store(out_ptr + out_off, mean_val + tl.load(mean_ptr))


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        out = torch.empty(shape[0] * shape[1], device=x.device, dtype=x.dtype)
        # mean over dim 1 (channels) of the flattened [B, C, H*W]
        grid = (shape[0] * shape[1],)
        _flatten_mean_kernel[grid](
            x, out, self.mean,
            shape[0], shape[1], shape[2], shape[3],
            BLOCK_C=1, BLOCK_HW=triton.next_power_of_2(shape[2] * shape[3]),
        )
        return out
