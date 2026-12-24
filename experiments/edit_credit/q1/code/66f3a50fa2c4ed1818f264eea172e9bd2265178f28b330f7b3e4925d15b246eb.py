import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fmod_bias_kernel(x_ptr, bias_ptr, out_ptr, half_feat, height, width,
                          total, BLOCK: tl.constexpr):
    n_out = height * width
    num_prog = tl.num_programs(0)
    start = tl.program_id(0) * BLOCK
    step = num_prog * BLOCK
    for off in range(start, total, step):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        hw = idx % n_out
        bf = idx // n_out
        h = hw // width
        w = hw % width
        batch = bf // half_feat
        f = bf % half_feat
        base = ((batch * (2 * half_feat) + f) * height + h) * width + w
        x_gate = tl.load(x_ptr + base, mask=mask, other=0.0)
        base_e = ((batch * (2 * half_feat) + (f + half_feat)) * height + h) * width + w
        x_excite = tl.load(x_ptr + base_e, mask=mask, other=0.0)
        result = x_gate * tl.sigmoid(x_excite)
        result = result - 2.0 * tl.floor(result / 2.0)
        bidx = (f * height + h) * width + w
        bias = tl.load(bias_ptr + bidx, mask=mask, other=0.0)
        result = result + bias
        obase = ((batch * half_feat + f) * height + h) * width + w
        tl.store(out_ptr + obase, result, mask=mask)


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
        total = x.shape[0] * self.half_feat * self.height * self.width
        grid = (256,)
        _glu_fmod_bias_kernel[grid](
            x, self.bias, out, self.half_feat, self.height, self.width,
            total, BLOCK=1024,
        )
        return out
