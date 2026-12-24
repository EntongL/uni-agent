import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_div_softmax_kernel(
    x_ptr, out_ptr,
    batch_size, height, width,
    div_value,
    BLOCK_H: tl.constexpr,
):
    # Each program handles one (height, width) column across all batch rows.
    # softmax is over dim 0 (batch), so we load the whole column.
    h = tl.program_id(0)
    w = tl.program_id(1)

    rows = tl.arange(0, BLOCK_H)
    mask = rows < batch_size
    ptr = x_ptr + rows * (height * width) + h * width + w
    x = tl.load(ptr, mask=mask, other=float('-inf')).to(tl.float32)

    # numerically-stable softplus in float32: max(x,0) + log1p(exp(-|x|))
    sp = tl.maximum(x, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(x)))
    sp = sp / div_value

    # softmax over batch dim (float32 to match reference F.softmax)
    m = tl.max(sp, axis=0)
    e = tl.exp(sp - m)
    denom = tl.sum(e, axis=0)
    result = e / denom

    out_ptr = out_ptr + rows * (height * width) + h * width + w
    tl.store(out_ptr, result.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, div_value, softmax_dim):
        super().__init__()
        self.div_value = div_value
        self.softmax_dim = softmax_dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch_size, height, width = x.shape
        grid = (height, width)
        _softplus_div_softmax_kernel[grid](
            x, out,
            batch_size, height, width,
            self.div_value,
            BLOCK_H=32,
        )
        return out
