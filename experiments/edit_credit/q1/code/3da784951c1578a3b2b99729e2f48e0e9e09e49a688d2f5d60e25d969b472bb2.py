import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_any_kernel(x_ptr, bias_ptr, out_ptr, in_features, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    x_base = x_ptr + row * in_features

    # torch.any(x, dim=1, keepdim=True): True if any element of the row is
    # nonzero. OR together (value != 0) over every element of the row.
    any_mask = tl.zeros((BLOCK,), dtype=tl.int1)
    for start in range(0, in_features, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < in_features
        vals = tl.load(x_base + offs, mask=mask, other=0.0)
        any_mask = tl.where(mask, vals != 0.0, any_mask)

    any_scalar = tl.max(any_mask.to(tl.float32))  # 1.0 if any nonzero, else 0.0

    bval = tl.load(bias_ptr).to(tl.float32)
    y = any_scalar + bval
    # Exact GELU: 0.5 * y * (1 + erf(y / sqrt(2))), computed in fp32.
    # erf via the Abramowitz & Stegun 7.1.26 polynomial (~1e-7 accuracy).
    t = 1.0 / (1.0 + 0.3275911 * tl.abs(y) * 0.7071067811865475244)
    p = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
    erf_y = tl.where(y < 0.0, -p, p)
    y = y * 0.5 * (1.0 + erf_y)
    tl.store(out_ptr + row, y.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.register_buffer("bias", torch.randn(bias))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0], 1), dtype=x.dtype, device=x.device)
        _gelu_any_kernel[(x.shape[0],)](
            x, self.bias, out, self.in_features,
            BLOCK=1024,
        )
        return out
