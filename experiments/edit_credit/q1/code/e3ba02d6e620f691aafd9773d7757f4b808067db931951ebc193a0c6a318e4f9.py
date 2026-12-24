import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_fmod_kernel(x_ptr, out_ptr, input_size, modulus, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * input_size
    offs = tl.arange(0, BLOCK)
    mask = offs < input_size
    vals = tl.load(base + offs, mask=mask, other=float('-inf'))
    max_val = tl.max(vals)
    # argmax: index of first occurrence of max
    is_max = (vals == max_val) & mask
    idx = tl.min(tl.where(is_max, offs, input_size))
    # fmod(idx, modulus) via integer arithmetic
    result = (idx - (idx // modulus) * modulus).to(tl.float32)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, dim, modulus):
        super().__init__()
        self.dim = dim
        self.modulus = modulus

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[0], dtype=torch.float32, device=x.device)
        input_size = x.shape[1]
        BLOCK = triton.next_power_of_2(input_size)
        _argmax_fmod_kernel[(x.shape[0],)](x, out, input_size, self.modulus, BLOCK=BLOCK)
        return out
