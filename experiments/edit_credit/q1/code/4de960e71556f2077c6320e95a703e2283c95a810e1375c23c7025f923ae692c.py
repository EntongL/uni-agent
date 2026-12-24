import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_split_cosine_kernel(
    x_ptr, out_ptr,
    in_features, half,
    leaky_slope, eps,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < half
    x1 = tl.load(x_ptr + row * in_features + cols, mask=mask, other=0.0)
    x2 = tl.load(x_ptr + row * in_features + half + cols, mask=mask, other=0.0)
    x1 = tl.where(x1 > 0, x1, x1 * leaky_slope)
    x2 = tl.where(x2 > 0, x2, x2 * leaky_slope)
    dot = tl.sum(x1 * x2)
    n1 = tl.sqrt(tl.sum(x1 * x1))
    n2 = tl.sqrt(tl.sum(x2 * x2))
    result = dot / (n1 * n2 + eps)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, in_features, leaky_slope):
        super().__init__()
        self.in_features = in_features
        self.leaky_slope = leaky_slope

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        half = self.in_features // 2
        out = torch.empty(batch, device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(half)
        _leaky_split_cosine_kernel[(batch,)](
            x, out,
            self.in_features, half,
            self.leaky_slope, 1e-6,
            BLOCK=BLOCK,
        )
        return out
