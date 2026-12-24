import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_lt_kernel(x_ptr, out_ptr, threshold, input_size, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < input_size
    x = tl.load(x_ptr + row * input_size + cols, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    softmax = exp / tl.sum(exp, axis=0)
    result = (softmax < threshold).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * input_size + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, threshold):
        super().__init__()
        self.threshold = threshold
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        BLOCK = triton.next_power_of_2(self.input_size)
        _softmax_lt_kernel[(x.shape[0],)](
            x, out, self.threshold, self.input_size, BLOCK=BLOCK
        )
        return out
