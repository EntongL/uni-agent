import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_chunk_kernel(x_ptr, rand_ptr, out_ptr, total, split_size, block_size: tl.constexpr):
    # Each program handles one chunk, computing smooth_l1_loss mean
    chunk = tl.program_id(0)
    col_offset = chunk * split_size
    acc = 0.0
    for start in range(0, total, block_size):
        idx = start + tl.arange(0, block_size)
        mask = idx < total
        row = idx // split_size
        col = idx % split_size
        x_val = tl.load(x_ptr + row * (2 * split_size) + col_offset + col, mask=mask, other=0.0)
        rand_val = tl.load(rand_ptr + row * split_size + col, mask=mask, other=0.0)
        diff = tl.abs(x_val - rand_val)
        loss = tl.where(diff < 1.0, 0.5 * diff * diff, diff - 0.5)
        acc += tl.sum(loss, axis=0)
    result = acc / total
    tl.store(out_ptr + chunk, result)


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        batch_size = x.shape[0]
        input_size = x.shape[1]
        num_chunks = input_size // self.split_size
        # Match reference: split then rand_like each chunk
        chunks = torch.split(x, self.split_size, dim=1)
        rand_chunks = [torch.rand_like(xi) for xi in chunks]
        rand_stacked = torch.cat(rand_chunks, dim=1)  # same shape as x
        out = torch.zeros(num_chunks, device=x.device, dtype=torch.float32)
        total = batch_size * self.split_size
        block_size = 1024
        grid = (num_chunks, 1)
        _smooth_l1_chunk_kernel[grid](
            x, rand_stacked, out, total, self.split_size,
            block_size=block_size,
        )
        return out
