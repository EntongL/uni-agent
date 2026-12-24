import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_kernel(X, Bias, Out,
                      B, F, HW,
                      BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // HW
    hw = pid % HW

    offs_f = tl.arange(0, F)
    offs_hw = tl.arange(0, BLOCK_HW)
    mask_hw = offs_hw < HW

    # base address for x[b, :, hw]
    base = b * (F * HW) + hw
    acc = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    for f in tl.range(0, F):
        ptr = X + (base + f * HW) + offs_hw
        x = tl.load(ptr, mask=mask_hw, other=0.0).to(tl.float32)
        acc += tl.math.tanh(x)

    bias_val = tl.load(Bias).to(tl.float32)
    result = acc + bias_val

    out_ptr = Out + b * HW + offs_hw
    tl.store(out_ptr, result, mask=mask_hw)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias_shape = bias_shape
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, F, H, W = x.shape
        HW = H * W
        out = torch.empty((B, 1, H, W), device=x.device, dtype=x.dtype)

        BLOCK_HW = triton.next_power_of_2(HW)
        grid = (B * HW,)
        _tanh_sum_kernel[grid](
            x, self.bias, out,
            B, F, HW,
            BLOCK_HW=BLOCK_HW,
        )
        return out


if __name__ == "__main__":
    in_features = 32
    bias_shape = (1, 1)
    batch_size = 16
    height, width = 32, 32
    m = ModelNew(in_features, bias_shape)
    x = torch.randn(batch_size, in_features, height, width)
    print(m(x).shape)
