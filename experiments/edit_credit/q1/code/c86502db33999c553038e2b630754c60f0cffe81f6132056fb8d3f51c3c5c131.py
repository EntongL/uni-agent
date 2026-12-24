import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fmod_bias_kernel(
    x_ptr, bias_ptr, out_ptr,
    F_half, HW,
    n_elements,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    # output flat index in [batch, F_half, H, W]
    # batch = offs // (F_half * HW)
    # within_batch = offs % (F_half * HW)
    # f = within_batch // HW
    # hw = within_batch % HW
    # input first half:  batch * (2*F_half) * HW + f * HW + hw
    # input second half: batch * (2*F_half) * HW + (F_half + f) * HW + hw
    within_batch = offs % (F_half * HW)
    f = within_batch // HW
    hw = within_batch % HW
    batch_stride = 2 * F_half * HW
    base = (offs // (F_half * HW)) * batch_stride
    first = tl.load(x_ptr + base + f * HW + hw, mask=mask, other=0.0)
    second = tl.load(x_ptr + base + (F_half + f) * HW + hw, mask=mask, other=0.0)
    # sigmoid: 1 / (1 + exp(-x))
    sig = 1.0 / (1.0 + tl.exp(-second))
    glu = first * sig
    # fmod(glu, 2.0)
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
        B, F, H, W = x.shape
        F_half = F // 2
        HW = H * W
        out = torch.empty(B, F_half, H, W, device=x.device, dtype=x.dtype)
        n_elements = out.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _glu_fmod_bias_kernel[grid](
            x, self.bias, out,
            F_half, HW,
            n_elements,
            BLOCK=BLOCK,
        )
        return out
