import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_kernel(X, Bias, Out,
                      F, HW,
                      s_out_b, s_out_hw,
                      BLOCK_HW: tl.constexpr):
    b = tl.program_id(0)
    offs_hw = tl.arange(0, BLOCK_HW)
    mask_hw = offs_hw < HW

    # x is contiguous with strides (F*HW, HW, W, 1); base of x[b, :, hw]
    base = b * (F * HW)
    acc = tl.zeros((BLOCK_HW,), dtype=tl.float32)
    for f in tl.range(0, F):
        ptr = X + (base + f * HW) + offs_hw
        x = tl.load(ptr, mask=mask_hw, other=0.0).to(tl.float32)
        acc += tl.math.tanh(x)

    bias_val = tl.load(Bias).to(tl.float32)
    result = acc + bias_val

    out_ptr = Out + b * s_out_b + offs_hw * s_out_hw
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
        # Reproduce the reference's exact physical layout:
        #   tanh(x).sum(dim=1, keepdim=True) -> (B,1,H,W) then + bias(1,1)
        # yields a broadcast VIEW with strides (H*W, 0, W, 1) and numel B*H*W.
        out = torch.empty((B, 1, H, W), device=x.device, dtype=x.dtype)
        out = out.as_strided((B, 1, H, W), (HW, 0, W, 1))

        BLOCK_HW = triton.next_power_of_2(HW)
        grid = (B,)
        _tanh_sum_kernel[grid](
            x, self.bias, out,
            F, HW,
            HW, W,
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
    o = m(x)
    print(o.shape, o.stride(), o.numel())
