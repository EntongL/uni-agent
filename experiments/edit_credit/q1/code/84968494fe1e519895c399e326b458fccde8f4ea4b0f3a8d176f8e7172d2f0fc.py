import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(x, out, pad_t, pad_b, pad_l, pad_r,
                      N, C, H, W, BLOCK: tl.constexpr):
    # out shape: (N, C, H + pad_t + pad_b, W + pad_l + pad_r)
    # Each program handles a chunk of the output flattened index space
    out_h = H + pad_t + pad_b
    out_w = W + pad_l + pad_r
    total = N * C * out_h * out_w
    pid = tl.program_id(0)
    # loop over tiles
    for off in range(pid * BLOCK, total, 256 * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        # compute output coords
        o = tl.where(mask, idx, 0)
        ow = o % out_w
        oh = (o // out_w) % out_h
        oc = (o // (out_w * out_h)) % C
        on = o // (out_w * out_h)
        # map to input coords
        ih = oh - pad_t
        iw = ow - pad_l
        in_mask = mask & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
        # input flat index
        in_idx = ((on * C + oc) * H + ih) * W + iw
        val = tl.load(x + in_idx, mask=in_mask, other=0.0)
        val = tl.where(val > 0, 1.0, tl.where(val < 0, -1.0, 0.0))
        tl.store(out + o, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        pad_t, pad_b, pad_l, pad_r = self.value
        N, C, H, W = x.shape
        out_h = H + pad_t + pad_b
        out_w = W + pad_l + pad_r
        out = torch.empty((N, C, out_h, out_w), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (256,)
        _pad_sign_kernel[grid](x, out, pad_t, pad_b, pad_l, pad_r,
                               N, C, H, W, BLOCK=BLOCK)
        return out
