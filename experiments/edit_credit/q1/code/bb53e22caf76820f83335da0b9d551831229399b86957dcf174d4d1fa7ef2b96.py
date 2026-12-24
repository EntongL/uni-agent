import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_logical_or_kernel(
    X_ptr,
    OUT_ptr,
    input_dim1,
    out_len,
    BLOCK_SIZE: tl.constexpr,
):
    b = tl.program_id(0)
    ob = tl.program_id(1)
    offs = ob * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < out_len

    # Flatten: row b of the flattened tensor is x[b, :] (C*H*W contiguous).
    x0 = tl.load(X_ptr + b * (2 * out_len) + offs, mask=mask)
    x1 = tl.load(X_ptr + b * (2 * out_len) + input_dim1 + offs, mask=mask)

    res = ((x0 != 0) | (x1 != 0)).to(OUT_ptr.dtype.element_ty)
    tl.store(OUT_ptr + b * out_len + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, flattened_size, input_dim1, input_dim2):
        super().__init__()
        self.input_dim1 = input_dim1
        self.input_dim2 = input_dim2
        self.out_len = input_dim2 - input_dim1

    def forward(self, x):
        B = x.shape[0]
        flat = x.reshape(B, -1)
        out_len = self.out_len
        out = torch.empty((B, out_len), device=x.device, dtype=flat.dtype)
        BLOCK_SIZE = 32
        grid = (B, triton.cdiv(out_len, BLOCK_SIZE))
        _flatten_logical_or_kernel[grid](flat, out, self.input_dim1, out_len, BLOCK_SIZE=BLOCK_SIZE)
        return out
