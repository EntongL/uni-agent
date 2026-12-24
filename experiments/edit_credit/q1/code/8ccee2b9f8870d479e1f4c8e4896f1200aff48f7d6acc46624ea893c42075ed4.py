import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_and_cos_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, num * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        mask_bool = (x > 0) & (x < 1)
        val = tl.where(mask_bool, 1.0, 0.0)
        res = tl.cos(val)
        tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.view(-1, *self.input_shape)
        flat = x.reshape(-1)
        n = flat.numel()
        out = torch.empty_like(flat, dtype=torch.float32)
        BLOCK = 1024
        grid = (256,)
        _logical_and_cos_kernel[grid](flat, out, n, BLOCK=BLOCK, num_warps=4)
        return out.view(x.shape)
