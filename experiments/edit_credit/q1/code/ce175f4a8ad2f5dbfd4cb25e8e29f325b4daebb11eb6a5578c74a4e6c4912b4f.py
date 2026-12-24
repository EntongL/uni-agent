import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zero_pad_kernel(x, out, N, C, H, W, OH, OW,
                      pad_l, pad_r, pad_t, pad_b,
                      BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # total output elements
    total = N * C * OH * OW
    # loop over output elements in tiles
    for start in range(0, total, BLOCK * tl.num_programs(0)):
        offs = start + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total
        # decompose linear index into (n, c, oh, ow)
        ow = offs % OW
        oh = (offs // OW) % OH
        c = (offs // (OW * OH)) % C
        n = offs // (OW * OH * C)
        # source coords
        sw = ow - pad_l
        sh = oh - pad_t
        valid = (sw >= 0) & (sw < W) & (sh >= 0) & (sh < H)
        src_idx = ((n * C + c) * H + sh) * W + sw
        val = tl.load(x + src_idx, mask=valid & mask, other=0.0)
        tl.store(out + offs, val, mask=mask)


@triton.jit
def _isin_kernel(x, elements, mask_out, N, C, H, W, num_elements,
                 BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    total = N * C * H * W
    for start in range(0, total, BLOCK * tl.num_programs(0)):
        offs = start + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total
        val = tl.load(x + offs, mask=mask, other=0.0)
        # check membership in elements
        found = tl.zeros([BLOCK], dtype=tl.int1)
        for e in range(0, num_elements):
            ev = tl.load(elements + e)
            found = found | (val == ev)
        tl.store(mask_out + offs, found.to(tl.float32), mask=mask)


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
        _zero_pad_kernel[grid](
            x, out, N, C, H, W, OH, OW,
            pad_l, pad_r, pad_t, pad_b,
            BLOCK=BLOCK,
        )
        num_elements = elements.shape[0]
        _isin_kernel[grid](
            x, elements, mask, N, C, H, W, num_elements,
            BLOCK=BLOCK,
        )
        return out, mask
