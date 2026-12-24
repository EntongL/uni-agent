import torch
import triton
import triton.language as tl


@triton.jit
def _kernel(x_ptr, y_ptr, out_mask_ptr, out_pow_ptr, in_features, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    result_mask = (x > 0) & (y < in_features)
    tl.store(out_mask_ptr + offs, result_mask.to(tl.float32), mask=mask)
    result_pow = x * x + y * y
    tl.store(out_pow_ptr + offs, result_pow, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x, y):
        out_mask = torch.empty_like(x)
        out_pow = torch.empty_like(x)
        N = x.numel()
        BLOCK = 128
        grid = ((N + BLOCK - 1) // BLOCK,)
        _kernel[grid](x, y, out_mask, out_pow, self.in_features, N, BLOCK=BLOCK)
        return out_mask, out_pow
