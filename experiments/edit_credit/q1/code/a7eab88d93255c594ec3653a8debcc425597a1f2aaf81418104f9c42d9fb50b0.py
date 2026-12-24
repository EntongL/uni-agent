import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_lt_kernel(x_ptr, out_ptr, threshold, input_size: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, input_size)
    x = tl.load(x_ptr + row * input_size + offs)
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    softmax = e / tl.sum(e, axis=0)
    res = tl.where(softmax < threshold, 1, 0)
    tl.store(out_ptr + row * input_size + offs, res)


class ModelNew(nn.Module):
    def __init__(self, input_size, threshold):
        super().__init__()
        self.input_size = input_size
        self.threshold = threshold

    def forward(self, x):
        out = torch.empty_like(x)
        grid = (x.shape[0],)
        _softmax_lt_kernel[grid](
            x, out, self.threshold, self.input_size,
            num_warps=1,
        )
        return out
