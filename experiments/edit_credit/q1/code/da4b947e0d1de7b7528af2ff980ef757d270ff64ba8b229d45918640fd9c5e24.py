import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_kernel(
    X, BIAS, OUT,
    B, F, H, W,
):
    # Each program handles one (b, hw) element and loops over F (dim=1).
    pid = tl.program_id(0)
    hw = pid % (H * W)
    b = pid // (H * W)

    acc = tl.zeros((), dtype=tl.float32)
    x_base = X + b * (F * H * W)
    for f in range(F):
        v = tl.load(x_base + f * (H * W) + hw).to(tl.float32)
        # tanh(v) = (1 - exp(-2v)) / (1 + exp(-2v))
        e = tl.exp(-2.0 * v)
        acc += (1.0 - e) / (1.0 + e)

    bias_val = tl.load(BIAS).to(tl.float32)
    out = acc + bias_val

    out_ptr = OUT + b * (H * W) + hw
    tl.store(out_ptr, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, F, H, W = x.shape
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)

        total = B * H * W
        grid = (total,)
        _tanh_sum_kernel[grid](
            x, self.bias, out,
            B, F, H, W,
        )
        return out
