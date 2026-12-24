import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_clamp_kernel(x_ptr, out_ptr, height, width, total_rows, min_clamp, INPUT_DIM: tl.constexpr):
    hw = height * width
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    while pid < total_rows:
        b = pid // hw
        hw_idx = pid % hw
        h = hw_idx // width
        w = hw_idx % width
        base = b * INPUT_DIM * hw + h * width + w
        offs = tl.arange(0, INPUT_DIM)
        ptrs = x_ptr + base + offs * hw
        x = tl.load(ptrs)
        x = x - tl.max(x, axis=0)
        exp = tl.exp(x)
        softmax = exp / tl.sum(exp, axis=0)
        result = tl.maximum(softmax, min_clamp)
        tl.store(out_ptr + base + offs * hw, result)
        pid += num_progs


class ModelNew(nn.Module):
    def __init__(self, input_dim, min_clamp):
        super().__init__()
        self.input_dim = input_dim
        self.min_clamp = min_clamp

    def forward(self, x):
        out = torch.empty_like(x)
        batch, input_dim, height, width = x.shape
        total_rows = batch * height * width
        grid = (256,)
        _softmax_clamp_kernel[grid](
            x, out, height, width, total_rows, self.min_clamp, INPUT_DIM=input_dim
        )
        return out
