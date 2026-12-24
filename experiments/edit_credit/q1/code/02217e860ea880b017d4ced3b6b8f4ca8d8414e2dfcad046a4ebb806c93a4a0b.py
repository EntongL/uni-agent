import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_fmod_kernel(x_ptr, out_ptr, reduce_size, other_size, modulus, BLOCK: tl.constexpr):
    col = tl.program_id(0)
    base = x_ptr + col
    offs = tl.arange(0, BLOCK)
    mask = offs < reduce_size
    vals = tl.load(base + offs * other_size, mask=mask, other=float('-inf'))
    max_val = tl.max(vals)
    # argmax: index of first occurrence of max
    is_max = (vals == max_val) & mask
    idx = tl.min(tl.where(is_max, offs, reduce_size))
    # fmod(idx, modulus) via integer arithmetic
    result = (idx - (idx // modulus) * modulus).to(tl.float32)
    tl.store(out_ptr + col, result)


class ModelNew(nn.Module):
    def __init__(self, dim, modulus):
        super().__init__()
        self.dim = dim
        self.modulus = modulus

    def forward(self, x):
        x = x.contiguous()
        # argmax over self.dim; here dim=0 reduces axis 0
        reduce_size = x.shape[self.dim]
        other_size = x.shape[1 - self.dim]
        out = torch.empty(other_size, dtype=torch.float32, device=x.device)
        BLOCK = triton.next_power_of_2(reduce_size)
        _argmax_fmod_kernel[(other_size,)](x, out, reduce_size, other_size, self.modulus, BLOCK=BLOCK)
        return out
