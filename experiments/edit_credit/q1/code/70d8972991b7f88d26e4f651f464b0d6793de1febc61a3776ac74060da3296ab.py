import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _eq_tanh_kernel(x_ptr, y_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    eqb = (x == y)
    eq_f = eqb.to(tl.float32)
    # tanh(a) = (e2m - 1) / (e2m + 1), e2m = exp(2a); inputs here are 0/1 but keep general form
    e2m = tl.exp(2.0 * eq_f)
    tanh_v = (e2m - 1.0) / (e2m + 1.0)
    tl.store(out_ptr + offsets, tanh_v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        N = x.numel()
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        if N <= 0:
            return out
        BLOCK_SIZE = 1024
        max_progs = 65535
        needed = (N + BLOCK_SIZE - 1) // BLOCK_SIZE
        while needed > max_progs:
            BLOCK_SIZE *= 2
            needed = (N + BLOCK_SIZE - 1) // BLOCK_SIZE
        grid = (needed,)
        _eq_tanh_kernel[grid](x, y, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
