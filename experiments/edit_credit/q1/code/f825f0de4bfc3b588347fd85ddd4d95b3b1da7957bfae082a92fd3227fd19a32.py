import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(x, tensor1, tensor2, out, divisor,
                     batch, in_c, pad1, pad2, spatial,
                     BLOCK_S: tl.constexpr, BLOCK_C: tl.constexpr):
    # spatial = H * W
    s = tl.program_id(0)
    n_spatial = tl.cdiv(spatial, BLOCK_S)
    for s_idx in range(s, n_spatial, tl.num_programs(0)):
        so = s_idx * BLOCK_S
        s_off = so + tl.arange(0, BLOCK_S)
        s_mask = s_off < spatial
        for b in range(0, batch):
            # region 1: x / divisor, channels [0, in_c)
            for c0 in range(0, in_c, BLOCK_C):
                c_off = c0 + tl.arange(0, BLOCK_C)
                c_mask = c_off < in_c
                mask = s_mask[:, None] & c_mask[None, :]
                xv = tl.load(x + ((b * in_c + c_off[None, :]) * spatial + s_off[:, None]),
                             mask=mask, other=0.0)
                tl.store(out + ((b * (in_c + pad1 + pad2) + c_off[None, :]) * spatial + s_off[:, None]),
                         xv / divisor, mask=mask)
            # region 2: tensor1 broadcast, channels [in_c, in_c+pad1)
            for c0 in range(0, pad1, BLOCK_C):
                c_off = c0 + tl.arange(0, BLOCK_C)
                c_mask = c_off < pad1
                mask = s_mask[:, None] & c_mask[None, :]
                v1 = tl.load(tensor1 + c_off, mask=c_mask, other=0.0)
                tl.store(out + ((b * (in_c + pad1 + pad2) + in_c + c_off[None, :]) * spatial + s_off[:, None]),
                         v1[None, :], mask=mask)
            # region 3: tensor2 broadcast, channels [in_c+pad1, in_c+pad1+pad2)
            for c0 in range(0, pad2, BLOCK_C):
                c_off = c0 + tl.arange(0, BLOCK_C)
                c_mask = c_off < pad2
                mask = s_mask[:, None] & c_mask[None, :]
                v2 = tl.load(tensor2 + c_off, mask=c_mask, other=0.0)
                tl.store(out + ((b * (in_c + pad1 + pad2) + in_c + pad1 + c_off[None, :]) * spatial + s_off[:, None]),
                         v2[None, :], mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        batch, in_c, H, W = x.shape
        spatial = H * W
        pad1 = self.channels - in_c
        pad2 = self.channels - in_c
        out = torch.empty((batch, in_c + pad1 + pad2, H, W),
                          dtype=x.dtype, device=x.device)
        grid = (256,)
        _div_cat_kernel[grid](
            x, self.tensor1, self.tensor2, out, self.divisor,
            batch, in_c, pad1, pad2, spatial,
            BLOCK_S=256, BLOCK_C=64,
        )
        return out
