import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(X, Out, TOTAL):
    # X: [batch, channels, H, W] = [16, 3, 64, 128]
    # compute relu then gelu, then max over channels (dim=1)
    # Output: [batch, 1, H, W] = [16, 1, 64, 128]
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    # total output elements = 16 * 64 * 128 = 131072
    for idx in range(pid, TOTAL, num_progs):
        b = idx // (64 * 128)
        rem = idx % (64 * 128)
        h = rem // 128
        w = rem % 128
        # loop over 3 channels
        max_val = -float('inf')
        for c in range(3):
            xidx = ((b * 3 + c) * 64 + h) * 128 + w
            x = tl.load(X + xidx)
            x = tl.maximum(x, 0.0)
            # gelu: x * 0.5 * (1 + erf(x / sqrt(2)))
            gelu = x * 0.5 * (1.0 + tl.math.erf(x * 0.7071067811865476))
            max_val = tl.maximum(max_val, gelu)
        tl.store(Out + idx, max_val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        total = x.shape[0] * 64 * 128
        out = torch.empty((x.shape[0], 1, 64, 128), device=x.device, dtype=x.dtype)
        grid = (256,)
        _relu_gelu_max_kernel[grid](x, out, total)
        return out
