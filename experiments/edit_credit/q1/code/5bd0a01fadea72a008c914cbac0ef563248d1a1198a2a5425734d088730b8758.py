import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(x_ptr, out_ptr, last_dim, total_out, BLOCK: tl.constexpr):
    # x shape: (..., last_dim) where last_dim = 2 * half
    # out shape: (..., half)
    # GLU: split last dim in half, result = gate * sigmoid(filter)
    # gate = x[..., :half], filter = x[..., half:]
    pid = tl.program_id(0)
    half = last_dim // 2
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total_out
    # offs indexes into the output tensor (flattened)
    # For output index i, we need:
    #   outer = i // half  (index into the leading dims)
    #   inner = i % half   (index into the last dim half)
    outer = offs // half
    inner = offs % half
    # x is flattened with last_dim = 2*half
    # x index for gate: outer * last_dim + inner
    # x index for filter: outer * last_dim + half + inner
    gate_idx = outer * last_dim + inner
    filt_idx = outer * last_dim + half + inner
    gate = tl.load(x_ptr + gate_idx, mask=mask, other=0.0)
    filt = tl.load(x_ptr + filt_idx, mask=mask, other=0.0)
    gate = tl.minimum(tl.maximum(gate, 0.0), 6.0)
    filt = tl.minimum(tl.maximum(filt, 0.0), 6.0)
    result = gate * tl.sigmoid(filt)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        last_dim = shape[-1]
        half = last_dim // 2
        out_shape = shape[:-1] + (half,)
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        total_out = out.numel()
        BLOCK = 256
        grid = (triton.cdiv(total_out, BLOCK),)
        _relu6_glu_kernel[grid](x, out, last_dim, total_out, BLOCK=BLOCK)
        return out
