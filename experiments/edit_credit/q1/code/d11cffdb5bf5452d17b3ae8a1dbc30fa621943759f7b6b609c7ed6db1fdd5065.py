import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sub_kernel(X, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=float('-inf'))
    x = x - tl.max(x, 0)
    e = tl.exp(x)
    e = e / tl.sum(e, 0)
    e = e - 0.5
    tl.store(Out + row * N + cols, e, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.num_classes = num_classes

    def forward(self, x):
        out = torch.empty_like(x)
        grid = (x.shape[0],)
        _softmax_sub_kernel[grid](x, out, x.shape[1], BLOCK=triton.next_power_of_2(x.shape[1]))
        return out
