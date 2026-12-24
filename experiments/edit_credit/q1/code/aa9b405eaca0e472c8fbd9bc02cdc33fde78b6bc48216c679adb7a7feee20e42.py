import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fmod_bias_kernel(
    x_ptr, bias_ptr, out_ptr,
    F, H, W,
    n_elements,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    # output index: [batch, F//2, H, W]
    F_half = F // 2
    HW = H * W
    batch = offs // (F_half * HW)
    rem = offs % (F_half * HW)
    f = rem // HW
    hw = rem % HW
    base = batch * F * HW
    first = tl.load(x_ptr + base + f * HW + hw, mask=mask, other=0.0)
    second = tl.load(x_ptr + base + (F_half + f) * HW + hw, mask=mask, other=0.0)
    # sigmoid via exp
    sig = tl.sigmoid(second)
    glu = first * sig
    # fmod(glu, 2.0): cast to int32 to truncate toward zero
    # glu/2.0 is in a reasonable range for int32 cast
    half = glu / 2.0
    trunc_half = half.to(tl.int32).to(tl.float32)
    result = glu - 2.0 * trunc_half
    bias = tl.load(bias_ptr + offs, mask=mask, other=0.0)
    result = result + bias
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, bias_shape):
        super().__init__()
        self.input_features = input_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty(
            x.shape[0], self.input_features // 2, x.shape[2], x.shape[3],
            device=x.device, dtype=x.dtype,
        )
        n_elements = out.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _glu_fmod_bias_kernel[grid](
            x, self.bias, out,
            self.input_features, x.shape[2], x.shape[3],
            n_elements,
            BLOCK=BLOCK,
        )
        return out
