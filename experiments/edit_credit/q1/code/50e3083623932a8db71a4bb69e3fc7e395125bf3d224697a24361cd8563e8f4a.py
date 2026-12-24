import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_exp_kernel(x_ptr, out_ptr, half_dim, total_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles a chunk of the output (total_elements = half_dim * batch * seq)
    # output index maps to input: out[i] = x[2*i] * sigmoid(x[2*i+1]) then exp
    out_start = pid * BLOCK
    out_end = tl.minimum(out_start + BLOCK, total_elements)
    for out_idx in range(out_start, out_end, BLOCK):
        offs = out_idx + tl.arange(0, BLOCK)
        mask = offs < total_elements
        a = tl.load(x_ptr + 2 * offs, mask=mask, other=0.0)
        b = tl.load(x_ptr + 2 * offs + 1, mask=mask, other=0.0)
        result = a * tl.sigmoid(b)
        result = tl.exp(result)
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        half_dim = shape[-1] // 2
        out_shape = list(shape[:-1]) + [half_dim]
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        total_elements = out.numel()
        BLOCK = 256
        grid = (1,)
        _glu_exp_kernel[(grid,)](x, out, half_dim, total_elements, BLOCK=BLOCK)
        return out
