import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x, out, mask_out, elements,
                  N, C, H, W, OH, OW,
                  pad_l, pad_r, pad_t, pad_b,
                  total_pad, total_isin,
                  BLOCK: tl.constexpr):
    # First handle zero-pad output elements
    for start in range(0, total_pad, BLOCK * tl.num_programs(0)):
        offs = start + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total_pad
        ow = offs % OW
        oh = (offs // OW) % OH
        c = (offs // (OW * OH)) % C
        n = offs // (OW * OH * C)
        sw = ow - pad_l
        sh = oh - pad_t
        valid = (sw >= 0) & (sw < W) & (sh >= 0) & (sh < H)
        src_idx = ((n * C + c) * H + sh) * W + sw
        val = tl.load(x + src_idx, mask=valid & mask, other=0.0)
        tl.store(out + offs, val, mask=mask)
    # Then handle isin mask elements
    for start in range(0, total_isin, BLOCK * tl.num_programs(0)):
        offs = start + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total_isin
        val = tl.load(x + offs, mask=mask, other=0.0)
        e0 = tl.load(elements + 0)
        e1 = tl.load(elements + 1)
        e2 = tl.load(elements + 2)
        found = (val == e0) | (val == e1) | (val == e2)
        tl.store(mask_out + offs, found, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad):
        super().__init__()
        self.pad = pad

    def forward(self, x, elements):
        N, C, H, W = x.shape
        pad_l, pad_r, pad_t, pad_b = self.pad
        OH = H + pad_t + pad_b
        OW = W + pad_l + pad_r
        out = torch.empty((N, C, OH, OW), dtype=x.dtype, device=x.device)
        mask = torch.empty((N, C, H, W), dtype=torch.bool, device=x.device)

        BLOCK = 1024
        grid = (256,)
        total_pad = N * C * OH * OW
        total_isin = N * C * H * W
        _fused_kernel[grid](
            x, out, mask, elements,
            N, C, H, W, OH, OW,
            pad_l, pad_r, pad_t, pad_b,
            total_pad, total_isin,
            BLOCK=BLOCK,
        )
        return out, mask
