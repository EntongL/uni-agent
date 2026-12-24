import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_kernel(x_ptr, r_ptr, out_ptr, batch_size, split_size, block_size: tl.constexpr):
    chunk = tl.program_id(0)
    col_offset = chunk * split_size
    total = batch_size * split_size
    acc = 0.0
    for start in range(0, total, block_size):
        idx = start + tl.arange(0, block_size)
        mask = idx < total
        row = idx // split_size
        col = idx % split_size
        x_val = tl.load(x_ptr + row * (2 * split_size) + col_offset + col, mask=mask, other=0.0)
        r_val = tl.load(r_ptr + row * split_size + col, mask=mask, other=0.0)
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
        n = i // self.split_size
        s = self.split_size
        r0 = torch.rand(b, s, device=x.device)
        r1 = torch.rand(b, s, device=x.device)
        r = torch.cat([r0, r1], dim=1)
        out = torch.empty(n, device=x.device, dtype=torch.float32)
        _smooth_l1_kernel[(n, 1)](x, r, out, b, s, block_size=1024)
        return out
