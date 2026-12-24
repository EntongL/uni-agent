import torch
import triton
import triton.language as tl


@triton.jit
def _sin_argmax_kernel(x_ptr, bias_ptr, out_ptr, width, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * width
    offs = tl.arange(0, BLOCK)
    mask = offs < width
    vals = tl.load(base + offs, mask=mask, other=float('-inf'))
    s = tl.sin(vals)
    best_val = tl.max(s)
    best_idx = tl.max(tl.where(s == best_val, offs, 0))
    result = best_idx + tl.load(bias_ptr)
    tl.store(out_ptr + row * width + offs, tl.full([BLOCK], result, dtype=tl.int64), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        batch, ch, h, w = x.shape
        out = torch.empty((batch, ch, h, w), dtype=torch.int64, device=x.device)
        grid = (batch * ch * h,)
        _sin_argmax_kernel[grid](x, self.bias, out, w, BLOCK=1024)
        return out
