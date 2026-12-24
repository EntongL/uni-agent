import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_lt_kernel(x_ptr, out_ptr, input_size: tl.constexpr, threshold):
    row = tl.program_id(0)
    offs = tl.arange(0, input_size)
    x = tl.load(x_ptr + row * input_size + offs)
    x = x - tl.max(x, axis=0)
    exp = tl.exp(x)
    denom = tl.sum(exp, axis=0)
    softmax = exp / denom
    result = softmax < threshold
    tl.store(out_ptr + row * input_size + offs, result)


class ModelNew(nn.Module):
    def __init__(self, input_size, threshold):
        super().__init__()
        self.input_size = input_size
        self.threshold = threshold

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        grid = (x.shape[0],)
        _softmax_lt_kernel[grid](
            x, out, self.input_size, self.threshold
        )
        return out
