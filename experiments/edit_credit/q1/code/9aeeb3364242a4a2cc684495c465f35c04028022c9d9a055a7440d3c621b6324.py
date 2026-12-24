import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fmod_bias_kernel(
    x_ptr, bias_ptr, out_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # GLU(dim=1): split input_features (dim=1) in half
    # x shape: [batch, input_features, height, width]
    # first half: [batch, F//2, H, W], second half: [batch, F//2, H, W]
    # out = first * sigmoid(second)
    # We process the output which has shape [batch, F//2, H, W]
    # For each output element at index i in [batch, F//2, H, W]:
    #   batch = i // ((F//2)*H*W)
    #   rem = i % ((F//2)*H*W)
    #   f = rem // (H*W)
    #   hw = rem % (H*W)
    # first half input index: batch*F*H*W + f*H*W + hw
    # second half input index: batch*F*H*W + (F//2 + f)*H*W + hw
    # We need F//2, H, W as constexpr or pass them.
    # Pass them via grid/block structure instead.
    # Actually simpler: pass F, H, W as runtime args.
    F_half = tl.num_programs(1)  # not ideal; use explicit args instead
    # We'll use a different approach: pass H, W, F as kernel args.


@triton.jit
def _glu_fmod_bias_kernel2(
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
    glu = first * tl.sigmoid(second)
    result = tl.fmod(glu, 2.0)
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
        _glu_fmod_bias_kernel2[grid](
            x, self.bias, out,
            self.input_features, x.shape[2], x.shape[3],
            n_elements,
            BLOCK=BLOCK,
        )
        return out
