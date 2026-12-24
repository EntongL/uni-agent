import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_kernel(
    x_ptr, out_ptr, numel,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    vals = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    gelu = 0.5 * vals * (1.0 + tl.math.erf(vals * 0.7071067811865476))
    tl.store(out_ptr + offs, gelu.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, num_features, eps, momentum):
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features=num_features, eps=eps, momentum=momentum)
        self.gelu = nn.GELU()
        self.eps = eps

    def forward(self, x):
        normalized = self.bn(x)
        out = torch.empty_like(normalized)
        numel = normalized.numel()
        grid = ((numel + 1023) // 1024,)
        _gelu_kernel[grid](
            normalized, out, numel,
            BLOCK=1024,
        )
        return out
