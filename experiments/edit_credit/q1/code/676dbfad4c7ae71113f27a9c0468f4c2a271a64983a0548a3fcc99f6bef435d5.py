import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_two_chunks(x_ptr, r0_ptr, r1_ptr, out_ptr, batch_size, split_size, block_size: tl.constexpr):
    # Program 0: chunk 0, Program 1: chunk 1
    chunk = tl.program_id(0)
    total = batch_size * split_size
    acc = 0.0
    for start in range(0, total, block_size):
        idx = start + tl.arange(0, block_size)
        mask = idx < total
        row = idx // split_size
        col = idx % split_size
        if chunk == 0:
            x_val = tl.load(x_ptr + row * (2 * split_size) + col, mask=mask, other=0.0)
            r_val = tl.load(r0_ptr + idx, mask=mask, other=0.0)
        else:
            x_val = tl.load(x_ptr + row * (2 * split_size) + split_size + col, mask=mask, other=0.0)
            r_val = tl.load(r1_ptr + idx, mask=mask, other=0.0)
        diff = tl.abs(x_val - r_val)
        loss = tl.where(diff < 1.0, 0.5 * diff * diff, diff - 0.5)
        acc += tl.sum(loss, axis=0)
    result = acc / total
    tl.store(out_ptr + chunk, result)


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        b, i = x.shape
        s = self.split_size
        n = i // s
        r0 = torch.rand(b, s, device=x.device)
        r1 = torch.rand(b, s, device=x.device)
        out = torch.empty(n, device=x.device, dtype=torch.float32)
        _smooth_l1_two_chunks[(n, 1)](x, r0, r1, out, b, s, block_size=1024)
        return out
