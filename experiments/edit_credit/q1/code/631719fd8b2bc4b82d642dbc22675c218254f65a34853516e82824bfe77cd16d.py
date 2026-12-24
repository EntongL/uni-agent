import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_exp_kernel(x_ptr, out_ptr, half_dim, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # x shape: [N, 2*half_dim] where N = batch*seq
    # GLU splits last dim in half: a = x[..., :half], b = x[..., half:]
    # out = a * sigmoid(b), then exp
    # total = N * half_dim output elements
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    n = offs // half_dim
    col = offs % half_dim
    a = tl.load(x_ptr + n * (2 * half_dim) + col, mask=mask, other=0.0)
    b = tl.load(x_ptr + n * (2 * half_dim) + half_dim + col, mask=mask, other=0.0)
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
        total = out.numel()
        BLOCK = 256
        grid = (triton.cdiv(total, BLOCK),)
        _glu_exp_kernel[grid](x, out, half_dim, total, BLOCK=BLOCK)
        return out
