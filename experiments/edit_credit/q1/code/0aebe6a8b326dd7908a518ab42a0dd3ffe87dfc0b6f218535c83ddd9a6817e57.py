import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_ge_kernel(x_ptr, bias_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    bias = tl.load(bias_ptr + offs, mask=mask)
    neg_inf = tl.full([1], float('-inf'), dtype=tl.float32)
    isneginf = (x == neg_inf)
    result = (isneginf.to(tl.float32) >= bias)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _isneginf_ge_kernel[grid](x, self.bias, out, n, BLOCK=BLOCK)
        return out
