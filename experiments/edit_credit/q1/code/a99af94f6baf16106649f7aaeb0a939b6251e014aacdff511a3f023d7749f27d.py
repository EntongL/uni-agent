import torch
import triton
import triton.language as tl


@triton.jit
def _triu_gelu_bias_kernel(X, Bias, Out, B, C, H, W, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    vals = tl.load(X + offs, mask=mask)
    # decompose flat index: offs = b * C*H*W + c * H*W + h * W + w
    w = offs % W
    hw_idx = offs // W
    h = hw_idx % H
    bc = hw_idx // H
    c = bc % C
    triu_mask = (h >= w) & mask
    result = tl.where(triu_mask, vals, 0.0)
    gelu = result * 0.5 * (1.0 + tl.erf(result * 0.7071067811865475))
    b_val = tl.load(Bias + c, mask=mask, other=0.0)
    out = gelu + b_val
    tl.store(Out + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.gelu = torch.nn.GELU()
        self.bias = torch.nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        B, C, H, W = x.shape
        total = B * C * H * W
        BLOCK = 8192
        grid = (triton.cdiv(total, BLOCK),)
        _triu_gelu_bias_kernel[grid](x, self.bias, out, B, C, H, W, total, BLOCK=BLOCK)
        return out
