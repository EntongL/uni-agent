import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fmod_bias_kernel(x_ptr, bias_ptr, out_ptr, batch, feat_half, hw, total, BLOCK: tl.constexpr):
    # x shape: (batch, 2*feat_half, hw)
    # out shape: (batch, feat_half, hw)
    # bias shape: (feat_half, hw)  (broadcast over batch)
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    for start in range(pid * BLOCK, total, num_progs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        hw_idx = offs % hw
        bf = offs // hw
        f = bf % feat_half
        b = bf // feat_half
        x_base = b * (2 * feat_half) * hw
        a = tl.load(x_ptr + x_base + f * hw + hw_idx, mask=mask, other=0.0)
        bb = tl.load(x_ptr + x_base + (f + feat_half) * hw + hw_idx, mask=mask, other=0.0)
        glu = a * tl.sigmoid(bb)
        q = tl.where(glu >= 0, tl.floor(glu / 2.0), tl.ceil(glu / 2.0))
        res = glu - q * 2.0
        bias = tl.load(bias_ptr + f * hw + hw_idx, mask=mask, other=0.0)
        out = res + bias
        tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, bias_shape):
        super().__init__()
        self.glu = nn.GLU(dim=1)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch = x.shape[0]
        feat_half = x.shape[1] // 2
        hw = x.shape[2] * x.shape[3]
        total = batch * feat_half * hw
        out = torch.empty(
            (batch, feat_half, x.shape[2], x.shape[3]),
            device=x.device,
            dtype=x.dtype,
        )
        grid = (256,)
        _glu_fmod_bias_kernel[grid](
            x, self.bias, out, batch, feat_half, hw, total, BLOCK=1024,
            num_warps=4,
        )
        return out
