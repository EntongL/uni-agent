import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_softmax_hardtanh_kernel(x_ptr, out_ptr, hidden_size: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, hidden_size)
    x = tl.load(x_ptr + row * hidden_size + cols)
    x = tl.maximum(x, 0.0)
    x = tl.exp(x - tl.max(x, axis=0))
    x = x / tl.sum(x, axis=0)
    x = tl.minimum(x, 1.0)
    tl.store(out_ptr + row * hidden_size + cols, x)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = self.fc1(x)
        act = torch.empty_like(x)
        _relu_softmax_hardtanh_kernel[(x.shape[0],)](x, act, self.hidden_size)
        out = self.fc2(act)
        return out
