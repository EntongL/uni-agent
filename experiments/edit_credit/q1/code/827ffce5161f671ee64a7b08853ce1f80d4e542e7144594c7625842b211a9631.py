import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _prelu_relu6_kernel(X_ptr, W_ptr, OUT_ptr,
                        M,
                        C,
                        HW,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < M

    x_vals = tl.load(X_ptr + offsets, mask=mask)

    # linear index i in flattened (B, C, H, W) -> c = (i // HW) % C
    c_idx = (offsets // HW) % C
    w_vals = tl.load(W_ptr + c_idx, mask=mask)

    # PReLU: max(0, x) + w * min(0, x)
    pos = tl.maximum(0.0, x_vals)
    neg = tl.minimum(0.0, x_vals)
    prelu_out = pos + w_vals * neg

    # ReLU6: clamp to [0, 6]
    result = tl.minimum(6.0, tl.maximum(0.0, prelu_out))

    tl.store(OUT_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, slope_init):
        super().__init__()
        self.prelu = nn.PReLU(num_features, init=slope_init)
        self.relu6 = nn.ReLU6()

    def forward(self, x):
        B, C, H, W = x.shape
        M = B * C * H * W
        HW = H * W
        weight = self.prelu.weight

        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(M, BLOCK_SIZE),)
        _prelu_relu6_kernel[grid](
            x, weight, out,
            M, C, HW,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
