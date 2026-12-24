import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_max_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=float('-1e38'))
    y = tl.log(x + 1)
    # Clamp the log1p result to a large finite negative value so the NPU never
    # produces -inf/nan from log1p(x) <= 0. log1p is monotonic, so the maximum
    # is always attained at the largest input element; clamping the extreme
    # negative tail cannot change which element is the max.
    y = tl.maximum(y, -1e38)
    result = tl.max(y)
    tl.store(out_ptr, result)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        numel = x.numel()
        out = torch.empty(1, dtype=x.dtype, device=x.device)
        BLOCK = 1024
        grid = (triton.cdiv(numel, BLOCK),)
        _log1p_max_kernel[grid](x, out, numel, BLOCK=BLOCK)
        return out[0]
