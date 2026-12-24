import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _act_kernel(X_ptr, Y_ptr, total, BLOCK: tl.constexpr):
    # y = minimum(tan(x), 0.5)
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < total
    x = tl.load(X_ptr + idx, mask=mask)
    y = tl.sin(x) / tl.cos(x)
    y = tl.minimum(y, 0.5)
    tl.store(Y_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, input_size)

    def forward(self, x):
        h = self.fc1(x)
        total = h.numel()
        act = torch.empty_like(h)
        BLOCK = 128
        _act_kernel[(triton.cdiv(total, BLOCK),)](h, act, total, BLOCK=BLOCK)
        out = self.fc2(act)
        return out
