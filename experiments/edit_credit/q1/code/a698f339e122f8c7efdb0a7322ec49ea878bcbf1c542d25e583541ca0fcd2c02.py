import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _floor_reshape_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    vals = tl.load(x_ptr + offs, mask=mask)
    vals = tl.floor(vals)
    tl.store(out_ptr + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, reshape_shape):
        super().__init__()
        self.reshape_shape = reshape_shape

    def forward(self, x):
        n_elements = x.numel()
        shape = list(self.reshape_shape)
        if -1 in shape:
            idx = shape.index(-1)
            known = 1
            for i, s in enumerate(shape):
                if i != idx:
                    known *= s
            shape[idx] = n_elements // known
        out = torch.empty(shape, dtype=x.dtype, device=x.device)
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _floor_reshape_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
