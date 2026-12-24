import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fmod_bias_kernel(x_ptr, bias_ptr, out_ptr,
                           input_features, height, width,
                           BLOCK: tl.constexpr):
    total = x_ptr.numel()
    batch = total // (input_features * height * width)
    half = input_features // 2
    out_total = batch * height * width * half

    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for base in range(pid * BLOCK, out_total, nprog * BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < out_total
        # decompose idx -> (b, h, w, f)
        f = idx % half
        rest = idx // half
        w = rest % width
        hw = rest // width
        h = hw % height
        b = hw // height

        base_in = b * input_features * height * width + h * width + w
        a = tl.load(x_ptr + base_in + f, mask=mask, other=0.0)
        b_val = tl.load(x_ptr + base_in + half + f, mask=mask, other=0.0)
        # GLU(dim=1): out = x[..., :half] * sigmoid(x[..., half:])
        sig = tl.sigmoid(b_val)
        glu = a * sig
        # fmod(glu, 2.0) = glu - 2.0 * floor(glu / 2.0)
        fmod_val = glu - 2.0 * tl.floor(glu / 2.0)
        bias_idx = h * width * half + w * half + f
        bias_val = tl.load(bias_ptr + bias_idx, mask=mask, other=0.0)
        result = fmod_val + bias_val
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, bias_shape):
        super().__init__()
        self.input_features = input_features
        self.bias_shape = bias_shape
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty(x.shape[0], x.shape[2], x.shape[3], self.input_features // 2,
                          dtype=x.dtype, device=x.device)
        height = x.shape[2]
        width = x.shape[3]
        grid = (256,)
        _glu_fmod_bias_kernel[grid](
            x, self.bias, out,
            self.input_features, height, width,
            BLOCK=1024,
        )
        return out
