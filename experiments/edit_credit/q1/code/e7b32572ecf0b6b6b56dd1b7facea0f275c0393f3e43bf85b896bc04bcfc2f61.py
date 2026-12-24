import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fmod_bias_kernel(x_ptr, bias_ptr, out_ptr, half_feat, height, width,
                          BLOCK: tl.constexpr):
    # x: [batch, input_features, height, width]; GLU splits dim=1 in half
    # out: [batch, half_feat, height, width]
    n_out = height * width
    prog = tl.program_id(0)
    # each program handles one (batch, half_feat) plane
    bf = prog // n_out
    hw = prog % n_out
    h = hw // width
    w = hw % width
    batch = bf // half_feat
    f = bf % half_feat
    # gate index = f, excite index = f + half_feat
    base = ((batch * (2 * half_feat) + f) * height + h) * width + w
    x_gate = tl.load(x_ptr + base)
    base_e = ((batch * (2 * half_feat) + (f + half_feat)) * height + h) * width + w
    x_excite = tl.load(x_ptr + base_e)
    result = x_gate * tl.sigmoid(x_excite)
    result = tl.fmod(result, 2.0)
    bidx = (f * height + h) * width + w
    bias = tl.load(bias_ptr + bidx)
    result = result + bias
    obase = ((batch * half_feat + f) * height + h) * width + w
    tl.store(out_ptr + obase, result)


class ModelNew(nn.Module):
    def __init__(self, input_features, bias_shape):
        super().__init__()
        self.half_feat = input_features // 2
        self.height = bias_shape[0]
        self.width = bias_shape[1]
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty((x.shape[0], self.half_feat, self.height, self.width),
                          dtype=x.dtype, device=x.device)
        grid = (x.shape[0] * self.half_feat * self.height * self.width,)
        _glu_fmod_bias_kernel[grid](
            x, self.bias, out, self.half_feat, self.height, self.width,
            BLOCK=1,
        )
        return out
