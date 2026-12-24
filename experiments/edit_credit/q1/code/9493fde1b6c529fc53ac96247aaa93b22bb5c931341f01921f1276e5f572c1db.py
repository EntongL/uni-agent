import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_tanh_kernel(
    x_ptr,          # input tensor (B, C, H, W)
    w_ptr,          # PReLU weights (C,)
    out_ptr,        # output tensor (B, C, H, W)
    B, C, H, W,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = block_offsets < B * C * H * W

    # Compute channel index for each element
    # flat index -> c = (i // (H*W)) % C
    HW = H * W
    c_idx = (block_offsets // HW) % C

    x_masked = tl.where(mask, block_offsets, 0)
    x_val = tl.load(x_ptr + x_masked, mask=mask)
    w_val = tl.load(w_ptr + c_idx, mask=mask)

    # PReLU: y = x if x >= 0 else w[c] * x
    y = tl.where(x_val >= 0, x_val, w_val * x_val)
    # tanh
    z = tl.math.tanh(y)

    tl.store(out_ptr + block_offsets, z, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        total_elements = B * C * H * W
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)
        _prelu_tanh_kernel[grid](
            x, self.prelu.weight, out,
            B, C, H, W,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
