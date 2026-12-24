import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_hardtanh_kernel(x_ptr, out_ptr, H, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * H
    out_base = out_ptr + row * H

    m = tl.full((), float("-inf"), tl.float32)
    for off in range(0, H, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < H
        x = tl.load(base + cols, mask=mask, other=float("-inf")).to(tl.float32)
        m = tl.maximum(m, tl.max(x, 0))

    denom = 0.0
    for off in range(0, H, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < H
        x = tl.load(base + cols, mask=mask, other=float("-inf")).to(tl.float32)
        e = tl.exp(x - m)
        denom += tl.sum(e, 0)

    for off in range(0, H, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < H
        x = tl.load(base + cols, mask=mask, other=float("-inf")).to(tl.float32)
        e = tl.exp(x - m) / denom
        e = tl.minimum(tl.maximum(e, -1.0), 1.0)
        tl.store(out_base + cols, e.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.hardtanh = nn.Hardtanh()
        self.fc2 = nn.Linear(hidden_size, num_classes)
        self.hidden_size = hidden_size
        self.fc1.to(torch.bfloat16)
        self.fc2.to(torch.bfloat16)

    def forward(self, x):
        x = x.to(torch.bfloat16)
        h1 = self.fc1(x)
        h1 = self.relu(h1)

        h = self.hidden_size
        sm = torch.empty_like(h1)
        BLOCK = 128
        while BLOCK > h:
            BLOCK //= 2
        _softmax_hardtanh_kernel[(h1.shape[0],)](h1, sm, h, BLOCK_SIZE=BLOCK)

        h2 = self.fc2(sm)
        return h2
