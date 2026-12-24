import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(x_ptr, bias_ptr, out_ptr, in_features, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    x_base = x_ptr + row * in_features
    s = tl.zeros((), dtype=tl.float32)
    for start in range(0, in_features, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < in_features
        vals = tl.load(x_base + offs, mask=mask, other=0.0)
        s += tl.sum(vals, axis=0)
    bval = tl.load(bias_ptr)
    tl.store(out_ptr + row, bval + s)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.register_buffer("bias", torch.randn(bias))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0], 1), dtype=x.dtype, device=x.device)
        _probe_kernel[(x.shape[0],)](x, self.bias, out, self.in_features, BLOCK=1024)
        return out
