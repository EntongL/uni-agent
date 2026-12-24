import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    # x has last dim of even size; GLU splits in half along last dim.
    # Last dim size = 16, so half = 8. We process element-wise:
    # For each output element at position i in the output (last dim size 8),
    # we need x[..., i] * sigmoid(x[..., i + 8]) after relu6.
    # Total elements in x = n_elements, output elements = n_elements // 2.
    # Map output index to input indices.
    # Output is flattened: for output flat index o,
    # last-dim index = o % 8, batch index = o // 8
    # Input a index: batch_index * 16 + (o % 8)
    # Input b index: batch_index * 16 + (o % 8) + 8
    out_offs = pid * BLOCK + tl.arange(0, BLOCK)
    out_mask = out_offs < (n_elements // 2)
    last_dim = 16
    half = 8
    batch_idx = out_offs // half
    last_idx = out_offs % half
    a_idx = batch_idx * last_dim + last_idx
    b_idx = batch_idx * last_dim + last_idx + half
    a = tl.load(x_ptr + a_idx, mask=out_mask, other=0.0)
    b = tl.load(x_ptr + b_idx, mask=out_mask, other=0.0)
    a = tl.minimum(tl.maximum(a, 0.0), 6.0)
    b = tl.minimum(tl.maximum(b, 0.0), 6.0)
    result = a * tl.sigmoid(b)
    tl.store(out_ptr + out_offs, result, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.empty(x.shape[0], x.shape[1], x.shape[2], x.shape[3] // 2,
                          device=x.device, dtype=x.dtype)
        BLOCK = 256
        grid = (triton.cdiv(n_elements // 2, BLOCK),)
        _relu6_glu_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
