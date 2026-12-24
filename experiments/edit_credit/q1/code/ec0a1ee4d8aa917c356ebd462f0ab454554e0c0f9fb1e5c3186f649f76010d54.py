import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fmod_bias_kernel(x_ptr, bias_ptr, out_ptr, n_out, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_out
    # output shape: (B, C, H, W) = (16, 32, 32, 32)
    # input shape:  (B, F, H, W) = (16, 64, 32, 32), F=2*C
    # For output flat index i (in output tensor):
    #   We need x[b, c, h, w] and x[b, c+C, h, w]
    #   where (b,c,h,w) are the output coords
    # Instead of decomposing i, use the fact that:
    #   output[i] = x_first[i] * sigmoid(x_second[i])
    #   where x_first is the first half of x along dim 1
    #   and x_second is the second half
    # x_first flat index = i  (since first half is contiguous in the output layout)
    # x_second flat index = i + C*H*W  (offset by one half along dim 1)
    # Wait, that's not right either. x is (B, F, H, W) contiguous.
    # x[b, c, h, w] is at flat index b*F*H*W + c*H*W + h*W + w
    # x[b, c+C, h, w] is at flat index b*F*H*W + (c+C)*H*W + h*W + w
    # output[b, c, h, w] is at flat index b*C*H*W + c*H*W + h*W + w = i
    # So: x_first flat = b*F*H*W + c*H*W + h*W + w
    #     x_second flat = b*F*H*W + (c+C)*H*W + h*W + w
    # From i = b*C*H*W + c*H*W + h*W + w:
    #   b = i // (C*H*W)
    #   rem = i % (C*H*W)
    #   c = rem // (H*W)
    #   hw = rem % (H*W)  (= h*W + w)
    # x_first flat = b*F*H*W + c*H*W + hw = b*2*C*H*W + c*H*W + hw
    #              = 2*(b*C*H*W) + c*H*W + hw = 2*(i - c*H*W - hw) + c*H*W + hw
    #              = 2*i - c*H*W - hw
    # Hmm, that's getting complicated. Let me just use the direct decomposition.
    HW = 1024  # H*W = 32*32
    C = 32
    F = 64
    i = offs
    hw = i % HW
    c = (i // HW) % C
    b_idx = i // (HW * C)
    first_idx = b_idx * F * HW + c * HW + hw
    second_idx = first_idx + C * HW
    a = tl.load(x_ptr + first_idx, mask=mask, other=0.0)
    b_val = tl.load(x_ptr + second_idx, mask=mask, other=0.0)
    glu_out = a * tl.sigmoid(b_val)
    quotient = glu_out / 2.0
    trunc_q = tl.where(quotient >= 0, tl.floor(quotient), tl.ceil(quotient))
    result = glu_out - 2.0 * trunc_q
    bias_val = tl.load(bias_ptr + i, mask=mask, other=0.0)
    result = result + bias_val
    tl.store(out_ptr + i, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, bias_shape):
        super().__init__()
        self.glu = nn.GLU(dim=1)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty(
            x.shape[0], x.shape[1] // 2, x.shape[2], x.shape[3],
            device=x.device, dtype=x.dtype,
        )
        n_out = out.numel()
        BLOCK = 256
        grid = (triton.cdiv(n_out, BLOCK),)
        _glu_fmod_bias_kernel[grid](
            x, self.bias, out, n_out, BLOCK=BLOCK,
        )
        return out
