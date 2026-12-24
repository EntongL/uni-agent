import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rand_and_smooth_l1_kernel(x_ptr, out_ptr, batch_size, split_size, block_size: tl.constexpr):
    # Each program handles one split chunk
    # Uses a xorshift-based PRNG to generate random values in [0, 1)
    chunk = tl.program_id(0)
    col_offset = chunk * split_size
    total = batch_size * split_size
    acc = 0.0
    # PRNG state initialized per chunk for reproducibility
    state = (chunk + 1) * 2654435761
    for start in range(0, total, block_size):
        idx = start + tl.arange(0, block_size)
        mask = idx < total
        row = idx // split_size
        col = idx % split_size
        x_val = tl.load(x_ptr + row * (2 * split_size) + col_offset + col, mask=mask, other=0.0)
        # Generate random values using a hash function
        # Use a simple but effective hash: multiply by large odd constant, take high bits
        seed_val = (idx + chunk * total).to(tl.int64)
        # xorshift64
        s = seed_val * 6364136223846793005 + 1442695040888963407
        s = (s ^ (s >> 33)) * 0xff51afd7ed558ccd
        s = (s ^ (s >> 29)) * 0xc4ceb9fe1a85ec53
        s = s ^ (s >> 33)
        # Convert to [0, 1) float
        rand_val = (s & 0x0000FFFFFFFFFFFF).to(tl.float32) / 4503599627370496.0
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
        out = torch.empty(num_chunks, device=x.device, dtype=torch.float32)
        block_size = 1024
        grid = (num_chunks, 1)
        _rand_and_smooth_l1_kernel[grid](
            x, out, batch_size, self.split_size,
            block_size=block_size,
        )
        return out
