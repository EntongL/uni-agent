import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_flatten_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for offset in range(0, n_elements, num_progs * BLOCK_SIZE):
        block = offset + pid * BLOCK_SIZE
        idx = block + tl.arange(0, BLOCK_SIZE)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        y = tl.log(1.0 + tl.exp(x))
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (256,)
        _softplus_flatten_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
