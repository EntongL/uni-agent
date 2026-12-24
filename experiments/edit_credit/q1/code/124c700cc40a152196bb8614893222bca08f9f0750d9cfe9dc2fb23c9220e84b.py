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
    # GLU(dim=1): split feats into two halves along axis 1
    # a = x[:, :half], b = x[:, half:]
    # g = a * sigmoid(b)
    # result = fmod(g, 2.0) + bias
    # bias shape: [half_feats, height, width]
    # out shape: [batch, half_feats, height, width]
    pid = tl.program_id(0)
    total = batch * half_feats * height * width
    for start in range(0, total, BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < total
        w_idx = idx % width
        hw_idx = (idx // width) % height
        hf_idx = (idx // (width * height)) % half_feats
        b_idx = idx // (width * height * half_feats)
        # a index: [b, hf, h, w]
        a_offset = ((b_idx * feats + hf_idx) * height + hw_idx) * width + w_idx
        # b index: [b, hf + half_feats, h, w]
        b_off = ((b_idx * feats + (hf_idx + half_feats)) * height + hw_idx) * width + w_idx
        a = tl.load(x_ptr + a_offset, mask=mask, other=0.0)
        b = tl.load(x_ptr + b_off, mask=mask, other=0.0)
        g = a * tl.sigmoid(b)
        res = tl.fmod(g, 2.0)
        # bias: [hf, h, w]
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
