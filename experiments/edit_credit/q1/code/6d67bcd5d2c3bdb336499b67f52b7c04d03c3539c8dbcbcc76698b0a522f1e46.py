import torch
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_reduce(x_ptr, rand_ptr, out_ptr, chunk_start, chunk_len, batch_size, BLOCK: tl.constexpr):
    # Each program handles one chunk (one split segment).
    # Computes smooth_l1_loss over the chunk and writes scalar to out_ptr.
    total = tl.zeros((), dtype=tl.float32)
    count = 0
    for i in range(0, batch_size, BLOCK):
        rows = i + tl.arange(0, BLOCK)
        mask = rows < batch_size
        for j in range(0, chunk_len):
            x_val = tl.load(x_ptr + rows * 256 + chunk_start + j, mask=mask, other=0.)
            r_val = tl.load(rand_ptr + rows * 256 + chunk_start + j, mask=mask, other=0.)
            diff = x_val - r_val
            adiff = tl.abs(diff)
            # smooth_l1: if |diff| < 1: 0.5 * diff^2 else diff - 0.5
            loss = tl.where(adiff < 1.0, 0.5 * diff * diff, adiff - 0.5)
            total += tl.sum(loss, axis=0)
            count += tl.sum(mask.to(tl.float32), axis=0)
    result = total / count
    tl.store(out_ptr, result)


@triton.jit
def _smooth_l1_loss_kernel(x_ptr, rand_ptr, out_ptr, num_chunks, chunk_len, batch_size, input_width, BLOCK: tl.constexpr):
    # num_chunks programs, each computes one scalar
    pid = tl.program_id(0)
    chunk_start = pid * chunk_len
    total = tl.zeros((), dtype=tl.float32)
    count = 0
    for i in range(0, batch_size, BLOCK):
        rows = i + tl.arange(0, BLOCK)
        mask = rows < batch_size
        for j in range(0, chunk_len):
            x_val = tl.load(x_ptr + rows * input_width + chunk_start + j, mask=mask, other=0.)
            r_val = tl.load(rand_ptr + rows * input_width + chunk_start + j, mask=mask, other=0.)
            diff = x_val - r_val
            adiff = tl.abs(diff)
            loss = tl.where(adiff < 1.0, 0.5 * diff * diff, adiff - 0.5)
            total += tl.sum(loss, axis=0)
            count += tl.sum(mask.to(tl.float32), axis=0)
    result = total / count
    tl.store(out_ptr + pid, result)


class ModelNew(torch.nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        batch_size, input_size = x.shape
        num_chunks = input_size // self.split_size
        rand = torch.rand_like(x)
        out = torch.empty(num_chunks, dtype=x.dtype, device=x.device)
        _smooth_l1_loss_kernel[(num_chunks,)](
            x, rand, out, num_chunks, self.split_size, batch_size, input_size,
            BLOCK=32,
        )
        return out
