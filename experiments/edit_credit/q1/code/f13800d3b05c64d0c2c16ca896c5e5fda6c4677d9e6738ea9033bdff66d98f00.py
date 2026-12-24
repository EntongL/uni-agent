import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_kernel(X, Bias, Out,
                     F, H, W,
                     s_out_b, s_out_h, s_out_w,
                     BLOCK_W: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)

    base = b * (F * H * W) + h * W
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for f in tl.range(0, F):
        x = tl.load(X + (base + f * (H * W)))
        acc += tl.math.tanh(x.to(tl.float32))

    bias_val = tl.load(Bias).to(tl.float32)
    result = acc + bias_val

    out_ptr = Out + b * s_out_b + h * s_out_h + tl.arange(0, BLOCK_W) * s_out_w
    tl.store(out_ptr, result.to(Out.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias_shape = bias_shape
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, F, H, W = x.shape
        out = torch.empty((B, 1, H, W), device=x.device, dtype=x.dtype)
        BLOCK_W = triton.next_power_of_2(W)
        grid = (B, H)
        _tanh_sum_kernel[grid](
            x, self.bias, out,
            F, H, W,
            out.stride(0), out.stride(2), out.stride(3),
            BLOCK_W=BLOCK_W,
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
