import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(x_ptr, bias_ptr, out_ptr, in_features,
                     BLOCK_IN: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * in_features
    acc = tl.zeros((BLOCK_IN,), dtype=tl.float32)
    offs = tl.arange(0, BLOCK_IN)
    for start in range(0, in_features, BLOCK_IN):
        mask = (start + offs) < in_features
        vals = tl.load(base + start + offs, mask=mask, other=0.0)
        acc = tl.maximum(acc, (vals != 0).to(tl.float32))
    flag = tl.max(acc)
    b = tl.load(bias_ptr)
    result = flag + b
    # GELU (erf form, matches nn.GELU default)
    result = 0.5 * result * (1.0 + tl.erf(result * 0.7071067811865476))
    tl.store(out_ptr + row, result)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0], 1), dtype=x.dtype, device=x.device)
        block_in = _next_pow2(self.in_features)
        grid = (x.shape[0],)
        _any_gelu_kernel[grid](
            x, self.bias, out, self.in_features,
            BLOCK_IN=block_in,
        )
        return out
