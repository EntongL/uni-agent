import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(x_ptr, w_ptr, out_ptr, channels, hw, BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    # Each program handles one batch element
    # x shape: (batch, channels, height, width)
    # PReLU applied element-wise, then normalize along dim=1 (channels)
    b = tl.program_id(0)
    # Load PReLU weight (num_parameters=1)
    w = tl.load(w_ptr)
    # Process all hw positions in blocks
    for hw_offset in range(0, hw, BLOCK_HW):
        hw_idx = hw_offset + tl.arange(0, BLOCK_HW)
        hw_mask = hw_idx < hw
        c_idx = tl.arange(0, BLOCK_C)
        # x[b, c, hw_pos] = x_ptr[b * channels * hw + c * hw + hw_pos]
        x_vals = tl.load(x_ptr + b * channels * hw + c_idx[None, :] * hw + hw_idx[:, None],
                         mask=hw_mask[:, None], other=0.0)
        # Apply PReLU: out = x if x > 0 else x * w
        x_vals = tl.where(x_vals > 0, x_vals, x_vals * w)
        # Normalize along channels (axis=1 of x_vals which is (BLOCK_HW, BLOCK_C))
        norm = tl.sqrt(tl.sum(x_vals * x_vals, axis=1))
        norm = tl.maximum(norm, 1e-12)
        result = x_vals / norm[:, None]
        tl.store(out_ptr + b * channels * hw + c_idx[None, :] * hw + hw_idx[:, None],
                 result, mask=hw_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.num_parameters = num_parameters
        self.init = init
        self.weight = nn.Parameter(torch.full((num_parameters,), init))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch, channels, height, width = x.shape
        hw = height * width
        BLOCK_C = 16
        BLOCK_HW = 32
        grid = (batch,)
        _prelu_normalize_kernel[grid](
            x, self.weight, out,
            channels, hw,
            BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW,
        )
        return out
