import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fmod_bias_kernel(
    x_ptr, bias_ptr, out_ptr,
    F_half, HW, B,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # Each program handles one (batch, f) pair for all HW spatial elements
    # Total programs: B * F_half
    b = pid // F_half
    f = pid % F_half
    offs = tl.arange(0, BLOCK)
    mask = offs < HW
    # input first half: [b, f, h, w] -> flat: b * (2*F_half)*HW + f*HW + hw
    # input second half: [b, F_half+f, h, w] -> flat: b * (2*F_half)*HW + (F_half+f)*HW + hw
    in_base = b * (2 * F_half) * HW
    first = tl.load(x_ptr + in_base + f * HW + offs, mask=mask, other=0.0)
    second = tl.load(x_ptr + in_base + (F_half + f) * HW + offs, mask=mask, other=0.0)
    sig = 1.0 / (1.0 + tl.exp(-second))
    glu = first * sig
    # fmod(glu, 2.0)
    half = glu / 2.0
    trunc_half = half.to(tl.int32).to(tl.float32)
    result = glu - 2.0 * trunc_half
    # bias: [F_half, H, W] -> flat: f*HW + hw
    bias = tl.load(bias_ptr + f * HW + offs, mask=mask, other=0.0)
    result = result + bias
    # output: [B, F_half, H, W] -> flat: b * F_half * HW + f * HW + hw
    out_offs = b * F_half * HW + f * HW + offs
    tl.store(out_ptr + out_offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, bias_shape):
        super().__init__()
        self.input_features = input_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, F, H, W = x.shape
        F_half = F // 2
        HW = H * W
        out = torch.empty(B, F_half, H, W, device=x.device, dtype=x.dtype)
        grid = (B * F_half,)
        BLOCK = triton.next_power_of_2(HW)
        _glu_fmod_bias_kernel[grid](
            x, self.bias, out,
            F_half, HW, B,
            BLOCK=BLOCK,
        )
        return out
