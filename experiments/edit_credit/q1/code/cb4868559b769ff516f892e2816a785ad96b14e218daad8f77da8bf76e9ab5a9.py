import torch
import triton
import triton.language as tl
from torch import nn


@triton.jit
def _prelu_relu6_kernel(X_ptr, Wt_ptr, OUT_ptr,
                        M,
                        C, H, W,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < M

    x = tl.load(X_ptr + offsets, mask=mask)

    WH = W * H
    c_idx = (offsets // WH) % C

    w_val = tl.load(Wt_ptr + c_idx, mask=mask)

    prelu = tl.maximum(0.0, x) + w_val * tl.minimum(0.0, x)
    result = tl.minimum(tl.maximum(0.0, prelu), 6.0)

    tl.store(OUT_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, slope_init):
        super().__init__()
        self.prelu = nn.PReLU(num_features, init=slope_init)
        self.relu6 = nn.ReLU6()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        M = B * C * H * W
        out = torch.empty_like(x)
        BLOCK_SIZE = 2048
        grid = (triton.cdiv(M, BLOCK_SIZE),)
        _prelu_relu6_kernel[grid](
            x, self.prelu.weight, out,
            M, C, H, W,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
