import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fmod_bias_kernel(x_ptr, bias_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    # x shape: (B, F, H, W); GLU(dim=1) splits F in half
    # B=16, F=64, H=32, W=32
    # first half index: B*H*W + (f//2)*H*W + (h*width + w) where f in [0, F//2)
    # We flatten over output: out has (B, F//2, H, W)
    # map linear out index -> (b, f2, hw)
    b = offs // (32 * 32)
    rem = offs % (32 * 32)
    f2 = rem // (32 * 32)
    hw = rem % (32 * 32)
    # x first half at (b, f2, hw)
    x_idx1 = (b * 64 + f2) * 32 * 32 + hw
    x_idx2 = (b * 64 + f2 + 32) * 32 * 32 + hw
    a = tl.load(x_ptr + x_idx1, mask=mask, other=0.0)
    bval = tl.load(x_ptr + x_idx2, mask=mask, other=0.0)
    # GLU: a * sigmoid(b)
    y = a * tl.sigmoid(bval)
    # fmod(y, 2.0)
    y = tl.fmod(y, 2.0)
    # add bias: bias shape (H//2, W, F//2) = (16, 32, 32)
    # out index (b, f2, hw) where hw = h*32 + w
    h = hw // 32
    w = hw % 32
    # bias index: (h//2, w, f2)
    bias_idx = (h // 2) * 32 * 32 + w * 32 + f2
    bv = tl.load(bias_ptr + bias_idx, mask=mask, other=0.0)
    tl.store(out_ptr + offs, y + bv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty((x.shape[0], x.shape[1] // 2, x.shape[2], x.shape[3]),
                          device=x.device, dtype=x.dtype)
        n_elements = out.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _glu_fmod_bias_kernel[grid](x, self.bias, out, n_elements, BLOCK=BLOCK)
        return out
