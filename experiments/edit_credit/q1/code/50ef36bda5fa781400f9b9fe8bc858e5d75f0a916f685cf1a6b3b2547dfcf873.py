import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_glu_kernel(x_ptr, out_ptr, in_features, BLOCK: tl.constexpr):
    # x shape: [batch, in_features]
    # silu applied to whole x, then GLU(dim=1) splits last dim in half
    # result shape: [batch, in_features // 2]
    batch = tl.num_programs(0)
    pid = tl.program_id(0)
    # each program handles one batch row
    half = in_features // 2
    offs = tl.arange(0, BLOCK)
    mask = offs < half
    # load first half (a) and second half (b)
    a = tl.load(x_ptr + pid * in_features + offs, mask=mask, other=0.0)
    b = tl.load(x_ptr + pid * in_features + half + offs, mask=mask, other=0.0)
    # silu(x) = x * sigmoid(x)
    silu_a = a * tl.sigmoid(a)
    silu_b = b * tl.sigmoid(b)
    # GLU: silu_a * silu_b
    result = silu_a * silu_b
    tl.store(out_ptr + pid * half + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        batch = x.shape[0]
        in_features = self.in_features
        half = in_features // 2
        out = torch.empty((batch, half), device=x.device, dtype=x.dtype)
        BLOCK = max(16, triton.next_power_of_2(half))
        _silu_glu_kernel[(batch,)](x, out, in_features, BLOCK=BLOCK)
        return out
