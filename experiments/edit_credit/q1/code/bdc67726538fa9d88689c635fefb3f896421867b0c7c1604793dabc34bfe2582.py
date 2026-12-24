import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(x_ptr, out_ptr, last_dim, total_rows, BLOCK: tl.constexpr):
    # x shape: (rows, last_dim) where rows = prod(shape[:-1])
    # GLU splits last_dim in half: gate = x[:, :last_dim//2], filter = x[:, last_dim//2:]
    # out = relu6(gate) * sigmoid(relu6(filter)), shape: (rows, last_dim//2)
    half = last_dim // 2
    pid = tl.program_id(0)
    row = pid
    if row < total_rows:
        offs = tl.arange(0, BLOCK)
        mask = offs < half
        gate = tl.load(x_ptr + row * last_dim + offs, mask=mask, other=0.0)
        filt = tl.load(x_ptr + row * last_dim + half + offs, mask=mask, other=0.0)
        gate = tl.minimum(tl.maximum(gate, 0.0), 6.0)
        filt = tl.minimum(tl.maximum(filt, 0.0), 6.0)
        result = gate * tl.sigmoid(filt)
        tl.store(out_ptr + row * half + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        shape = x.shape
        last_dim = shape[-1]
        half = last_dim // 2
        out_shape = shape[:-1] + (half,)
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        total_rows = x.numel() // last_dim
        BLOCK = triton.next_power_of_2(half)
        grid = (total_rows,)
        _relu6_glu_kernel[grid](x, out, last_dim, total_rows, BLOCK=BLOCK)
        return out
