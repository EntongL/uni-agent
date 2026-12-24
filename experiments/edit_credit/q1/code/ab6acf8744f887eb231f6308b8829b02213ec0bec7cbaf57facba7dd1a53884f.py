import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ri_tan_kernel(x_ptr, out_ptr, n_elem, values, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    src_idx = offs // values
    src = tl.load(x_ptr + src_idx, mask=mask)
    s = tl.sin(src)
    c = tl.cos(src)
    val = s / c
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        values = self.repeat_interleave_values
        dim = self.repeat_interleave_dim

        if x.dim() == 1:
            n = x.numel()
            out_shape = (n * values,)
        else:
            n = x.shape[dim]
            out_shape = list(x.shape)
            out_shape[dim] = n * values
            out_shape = tuple(out_shape)

        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        x_flat = x.contiguous()
        out_flat = out.reshape(-1)
        total = out_flat.numel()

        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _ri_tan_kernel[grid](x_flat, out_flat, total, values, BLOCK_SIZE=BLOCK_SIZE)

        return out


def get_inputs():
    x = torch.tensor([1, 2, 3], dtype=torch.float32)
    return [x]


def get_init_inputs():
    return [3, 0]
