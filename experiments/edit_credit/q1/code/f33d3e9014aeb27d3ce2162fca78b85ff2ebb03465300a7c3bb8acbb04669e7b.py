import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_ge_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    s = tl.sigmoid(x)
    res = (s >= 0.5).to(tl.int8)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        orig_shape = x.shape
        orig_dtype = x.dtype
        x2 = x.reshape(-1)
        n_elements = x2.numel()
        out = torch.empty_like(x2, dtype=torch.int8)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sigmoid_ge_kernel[grid](x2, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        out = out.reshape(orig_shape)
        if out.dtype != orig_dtype:
            out = out.to(orig_dtype)
        return out
