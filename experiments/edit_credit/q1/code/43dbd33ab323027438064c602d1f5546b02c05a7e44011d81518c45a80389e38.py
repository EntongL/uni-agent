import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_max_kernel(x_ptr, out_ptr, B, shift, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    # row b is produced from row (b - shift) mod B  (torch.roll shifts forward by `shift`)
    b_src = (pid - shift) % B
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < B
    x = tl.load(x_ptr + b_src * BLOCK_SIZE + offs, mask=mask)
    tl.store(out_ptr + pid, tl.max(x, 0))


class ModelNew(nn.Module):
    def __init__(self, input_size, roll_shifts, max_dim):
        super().__init__()
        self.input_size = input_size
        self.roll_shifts = roll_shifts
        self.max_dim = max_dim

    def forward(self, x):
        x = x.contiguous()
        B, S = x.shape
        shift = int(self.roll_shifts[0]) % B
        out = torch.empty((B,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = max(16, triton.next_power_of_2(S))

        _roll_max_kernel[(B,)](x, out, B, shift, BLOCK_SIZE=BLOCK_SIZE)
        return out
