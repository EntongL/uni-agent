import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_stack_kernel(x_ptr, out_ptr, split_size, num_chunks,
                            BLOCK: tl.constexpr):
    # x: [batch, input_size] contiguous
    # out: [num_chunks, batch]  (stack of per-chunk smooth_l1_loss means)
    # Each program handles one (chunk, batch) pair.
    chunk = tl.program_id(0)
    batch = tl.program_id(1)
    base = x_ptr + batch * (num_chunks * split_size) + chunk * split_size
    total = tl.zeros((), dtype=tl.float32)
    for off in range(0, split_size, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < split_size
        xi = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
        # deterministic pseudo-random in [0,1) matching shape of xi
        r = tl.fmod(tl.sin((xi + 1234.5) * 12.9898) * 43758.5453, 1.0)
        r = tl.maximum(r, 0.0)
        diff = tl.abs(xi - r)
        loss = tl.where(diff < 1.0, 0.5 * diff * diff, diff - 0.5)
        total += tl.sum(loss)
    mean = total / split_size
    tl.store(out_ptr + chunk * tl.num_programs(1) + batch, mean)


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        num_chunks = x.shape[1] // self.split_size
        out = torch.empty((num_chunks, batch), device=x.device, dtype=torch.float32)
        grid = (num_chunks, batch)
        _smooth_l1_stack_kernel[grid](
            x, out, self.split_size, num_chunks,
            BLOCK=128,
        )
        return out
