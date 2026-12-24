import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_kernel(X, BIAS, OUT,
                     in_features, hw,
                     BLOCK_F: tl.constexpr, BLOCK_W: tl.constexpr):
    b = tl.program_id(0)

    base = X + b * in_features * hw

    offs_f = tl.arange(0, BLOCK_F)
    offs_w = tl.arange(0, BLOCK_W)

    f_mask = offs_f < in_features
    w_mask = offs_w < hw

    # 2D tile over (in_features, hw); x is (B, in_features, hw) contiguous
    ptrs = base + offs_f[:, None] * hw + offs_w[None, :]
    mask = f_mask[:, None] & w_mask[None, :]
    v = tl.load(ptrs, mask=mask, other=0.0)
    acc = tl.sum(tl.math.tanh(v), axis=0)   # reduce over in_features -> (BLOCK_W,)

    bval = tl.load(BIAS)

    out_ptr = OUT + b * hw + offs_w
    tl.store(out_ptr, acc + bval, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, F, H, W = x.shape
        hw = H * W
        x2d = x.view(B, F, hw)
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)
        out2d = out.view(B, hw)

        BLOCK_F = triton.next_power_of_2(F)
        BLOCK_W = triton.next_power_of_2(hw)
        grid = (B,)
        _tanh_sum_kernel[grid](x2d, self.bias, out2d, F, hw,
                               BLOCK_F=BLOCK_F, BLOCK_W=BLOCK_W)
        return out
