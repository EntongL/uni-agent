import torch
import triton
import triton.language as tl


@triton.jit
def _neg_isnan_kernel(X, OUT, total_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements
    x = tl.load(X + offsets, mask=mask)
    xi = x.to(tl.uint32, bitcast=True)
    # IEEE-754 float32 NaN: exponent bits all 1, mantissa nonzero. Sign bit
    # irrelevant; negation only flips sign so isnan(neg(x)) == isnan(x).
    isnan = (xi & 0x7FFFFF) > 0x7F8000
    tl.store(OUT + offsets, isnan, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty_like(x, dtype=torch.bool)
        x_flat = x.reshape(-1)
        out_flat = out.reshape(-1)
        total_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)
        _neg_isnan_kernel[grid](x_flat, out_flat, total_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
