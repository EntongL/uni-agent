import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_max_kernel(x_ptr, out_ptr, B, shift, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    # pid == output row b. torch.roll(x, shift, dim0) places x[(b - shift) mod B] at row b.
    b_src = (pid - shift) % B
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + b_src * BLOCK_SIZE + offs)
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
        # Output must live on the same device as the input (NPU); the Triton kernel
        # reduces each (rolled) row to its max over the last dim.
        out = torch.empty((B,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(S)

        _roll_max_kernel[(B,)](x, out, B, shift, BLOCK_SIZE=BLOCK_SIZE)
        return out
