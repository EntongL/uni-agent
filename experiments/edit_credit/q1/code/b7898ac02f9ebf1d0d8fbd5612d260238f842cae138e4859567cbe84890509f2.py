import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(x_ptr, out_ptr, n_out, last_dim, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_out
    D = last_dim // 2
    # output flat index -> (batch_flat, last_dim_pos)
    last_dim_pos = offs % D
    batch_flat = offs // D
    # x index for first half: batch_flat * last_dim + last_dim_pos
    # x index for second half: batch_flat * last_dim + D + last_dim_pos
    x_a_idx = batch_flat * last_dim + last_dim_pos
    x_b_idx = batch_flat * last_dim + D + last_dim_pos
    x_a = tl.load(x_ptr + x_a_idx, mask=mask, other=0.0)
    x_b = tl.load(x_ptr + x_b_idx, mask=mask, other=0.0)
    # ReLU6: clamp to [0, 6]
    x_a = tl.minimum(tl.maximum(x_a, 0.0), 6.0)
    x_b = tl.minimum(tl.maximum(x_b, 0.0), 6.0)
    # GLU: x_a * sigmoid(x_b)
    result = x_a * tl.sigmoid(x_b)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        last_dim = shape[-1]
        D = last_dim // 2
        out_shape = list(shape[:-1]) + [D]
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        n_out = out.numel()
        BLOCK = 128
        grid = (triton.cdiv(n_out, BLOCK),)
        _relu6_glu_kernel[grid](x, out, n_out, last_dim, BLOCK=BLOCK)
        return out
