import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(X, Out, N, BLOCK: tl.constexpr):
    # X: [batch, channels, H, W]; compute relu then gelu, then max over channels (dim=1)
    # Output: [batch, 1, H, W]
    pid = tl.program_id(0)
    # each program handles one (batch, h, w) position
    HW = N
    b = pid // HW
    rem = pid % HW
    h = rem // 32
    w = rem % 32
    # loop over channels
    max_val = -float('inf')
    for c in range(3):
        idx = ((b * 3 + c) * 64 + h) * 128 + w
        x = tl.load(X + idx)
        x = tl.maximum(x, 0.0)
        # gelu: x * 0.5 * (1 + erf(x / sqrt(2)))
        gelu = x * 0.5 * (1.0 + tl.math.erf(x * 0.7071067811865476))
        max_val = tl.maximum(max_val, gelu)
    out_idx = (b * 64 + h) * 128 + w
    tl.store(Out + out_idx, max_val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty((x.shape[0], 1, 64, 128), device=x.device, dtype=x.dtype)
        grid = (x.shape[0] * 64 * 128,)
        _relu_gelu_max_kernel[grid](x, out, 128)
        return out
