import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_mean_kernel(x_ptr, out_ptr, height, width,
                         INPUT_SIZE: tl.constexpr, BLOCK_HW: tl.constexpr):
    # x: [batch, input_size, height, width]
    # softmax over dim=1 (input_size), then mean over dim=1 -> [batch, height, width]
    pid = tl.program_id(0)
    hw_total = height * width
    for hw_start in range(0, hw_total, BLOCK_HW):
        hw_idx = hw_start + tl.arange(0, BLOCK_HW)
        mask_hw = hw_idx < hw_total
        base = x_ptr + pid * INPUT_SIZE * hw_total
        offs = tl.arange(0, INPUT_SIZE)
        x = tl.load(base + offs[:, None] * hw_total + hw_idx[None, :],
                    mask=mask_hw[None, :], other=float('-inf'))
        x_max = tl.max(x, axis=0)
        exp = tl.exp(x - x_max)
        denom = tl.sum(exp, axis=0)
        softmax = exp / denom
        result = tl.sum(softmax, axis=0) / INPUT_SIZE
        tl.store(out_ptr + pid * hw_total + hw_idx, result, mask=mask_hw)


class ModelNew(nn.Module):
    def __init__(self, input_size, mean_dim):
        super().__init__()
        self.mean_dim = mean_dim
        self.input_size = input_size

    def forward(self, x):
        batch, input_size, height, width = x.shape
        out = torch.empty((batch, height, width), device=x.device,
                          dtype=torch.float32)
        grid = (batch,)
        _softmax_mean_kernel[grid](
            x, out, height, width,
            INPUT_SIZE=input_size, BLOCK_HW=1024)
        return out
