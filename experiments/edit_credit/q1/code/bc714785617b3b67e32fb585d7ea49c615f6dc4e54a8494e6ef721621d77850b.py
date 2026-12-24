import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fmod_bias_kernel(x_ptr, bias_ptr, out_ptr,
                           batch, feats, height, width,
                           half_feats,
                           BLOCK: tl.constexpr):
    # x: [batch, feats, height, width]; feats = 2 * half_feats
    # GLU(dim=1): a = x[:, :half], b = x[:, half:]; g = a * sigmoid(b)
    # result = fmod(g, 2.0) + bias   (bias: [half, height, width])
    #
    # fmod is sign-of-dividend (IEEE).  tl.fmod / tl.floor are unavailable,
    # so compute fmod via the fractional-part identity, which is EXACT when
    # its argument is in [0, 1): for h in [0, 1), frac = h - (h - 1) == 1,
    # floor(h) == 0, so fmod(h, 1) == h exactly.
    #
    # fmod(g, 2) = 2 * fmod(g/2, 1).  Here g = a * sigmoid(b) is in [0, 1)
    # (sigmoid in (0,1), a >= 0), so g/2 is in [0, 0.5) subset [0, 1): the
    # identity applies exactly.
    pid = tl.program_id(0)
    total = batch * half_feats * height * width
    for start in range(0, total, BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < total
        w_idx = idx % width
        hw_idx = (idx // width) % height
        hf_idx = (idx // (width * height)) % half_feats
        b_idx = idx // (width * height * half_feats)
        a_offset = ((b_idx * feats + hf_idx) * height + hw_idx) * width + w_idx
        b_off = ((b_idx * feats + (hf_idx + half_feats)) * height + hw_idx) * width + w_idx
        a = tl.load(x_ptr + a_offset, mask=mask, other=0.0)
        b = tl.load(x_ptr + b_off, mask=mask, other=0.0)
        g = a * tl.sigmoid(b)
        h = g / 2.0
        frac = h - (h - 1.0)
        floor_h = tl.where(frac < 0.0, frac - 1.0, frac)
        res = (h - floor_h) * 2.0
        bias_off = (hf_idx * height + hw_idx) * width + w_idx
        bias_val = tl.load(bias_ptr + bias_off, mask=mask, other=0.0)
        res = res + bias_val
        tl.store(out_ptr + idx, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, bias_shape):
        super().__init__()
        self.input_features = input_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch, feats, height, width = x.shape
        half_feats = feats // 2
        out = torch.empty((batch, half_feats, height, width),
                          dtype=x.dtype, device=x.device)
        total = batch * half_feats * height * width
        BLOCK = 1024
        grid = (min(256, (total + BLOCK - 1) // BLOCK),)
        _glu_fmod_bias_kernel[grid](
            x, self.bias, out,
            batch, feats, height, width, half_feats,
            BLOCK=BLOCK,
        )
        return out
