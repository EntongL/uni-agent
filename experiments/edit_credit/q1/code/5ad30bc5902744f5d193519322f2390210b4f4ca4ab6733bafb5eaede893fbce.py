import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fmod_bias_kernel(x_ptr, bias_ptr, out_ptr, n_out, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_out
    # output shape: (N, C/2, H, W) = (16, 32, 32, 32)
    W = 32
    HW = 1024
    C2 = 32
    w = offs % W
    hw = (offs // W) % HW
    c = (offs // HW) % C2
    n = offs // (HW * C2)
    # x shape: (N, C, H, W) = (16, 64, 32, 32)
    # GLU along dim=1: first half C=0..31, second half C=32..63
    first_idx = n * 64 * HW + c * HW + hw
    second_idx = first_idx + 32 * HW
    a = tl.load(x_ptr + first_idx, mask=mask, other=0.0)
    b_val = tl.load(x_ptr + second_idx, mask=mask, other=0.0)
    glu_out = a * tl.sigmoid(b_val)
    # fmod(glu_out, 2.0): truncation toward zero
    quotient = glu_out / 2.0
    trunc_q = tl.where(quotient >= 0, tl.floor(quotient), tl.ceil(quotient))
    result = glu_out - 2.0 * trunc_q
    # bias shape: (C/2, H, W) = (32, 32, 32)
    bias_idx = c * HW + hw
    bias_val = tl.load(bias_ptr + bias_idx, mask=mask, other=0.0)
    result = result + bias_val
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, bias_shape):
        super().__init__()
        self.glu = nn.GLU(dim=1)
        torch.manual_seed(0)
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
