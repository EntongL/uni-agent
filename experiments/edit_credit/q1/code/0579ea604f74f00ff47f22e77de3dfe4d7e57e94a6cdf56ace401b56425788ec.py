import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_softmax_kernel(x_ptr, out_ptr, H, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * H
    out_base = out_ptr + row * H

    m = tl.full((), float("-inf"), tl.float32)
    for off in range(0, H, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < H
        x = tl.load(base + cols, mask=mask, other=float("-inf")).to(tl.float32)
        x = tl.maximum(x, 0.0)
        m = tl.maximum(m, tl.max(x, 0))

    denom = 0.0
    for off in range(0, H, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < H
        x = tl.load(base + cols, mask=mask, other=float("-inf")).to(tl.float32)
        x = tl.maximum(x, 0.0)
        e = tl.exp(x - m)
        denom += tl.sum(e, 0)

    for off in range(0, H, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < H
        x = tl.load(base + cols, mask=mask, other=float("-inf")).to(tl.float32)
        x = tl.maximum(x, 0.0)
        e = tl.exp(x - m) / denom
        tl.store(out_base + cols, e, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.hardtanh = nn.Hardtanh()
        self.fc2 = nn.Linear(hidden_size, num_classes)
        self.hidden_size = hidden_size

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)

        h = self.hidden_size
        out = torch.empty_like(x)
        BLOCK = 128
        while BLOCK > h:
            BLOCK //= 2
        _relu_softmax_kernel[(x.shape[0],)](x, out, h, BLOCK_SIZE=BLOCK)

        x = self.hardtanh(out)
        x = self.fc2(x)
        return x
