import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool2d_relu_kernel(
    X, OUT,
    N, C, H, W, OH, OW,
    BLOCK_IH: tl.constexpr,
    BLOCK_IW: tl.constexpr,
):
    pid = tl.program_id(0)
    # pid encodes (n, c, oh, ow): pid = ((n * C + c) * OH + oh) * OW + ow
    ow = pid % OW
    tmp = pid // OW
    oh = tmp % OH
    tmp = tmp // OH
    c = tmp % C
    n = tmp // C

    # adaptive input boundaries (integer floor / ceil form)
    start_h = (oh * H) // OH
    end_h = ((oh + 1) * H + (OH - 1)) // OH
    start_w = (ow * W) // OW
    end_w = ((ow + 1) * W + (OW - 1)) // OW

    ih_len = end_h - start_h
    iw_len = end_w - start_w

    base = X + (n * C + c) * H * W

    acc = tl.zeros((BLOCK_IH, BLOCK_IW), dtype=X.dtype.element_ty)
    cnt = tl.zeros((BLOCK_IH, BLOCK_IW), dtype=X.dtype.element_ty)

    ih_off = tl.arange(0, BLOCK_IH)
    iw_off = tl.arange(0, BLOCK_IW)

    for ih0 in range(0, ih_len, BLOCK_IH):
        for iw0 in range(0, iw_len, BLOCK_IW):
            rh = ih0 + ih_off
            cw = iw0 + iw_off
            mask_h = rh < ih_len
            mask_w = cw < iw_len
            mask = mask_h[:, None] & mask_w[None, :]
            gh = start_h + rh
            gw = start_w + cw
            ptrs = base + gh[:, None] * W + gw[None, :]
            vals = tl.load(ptrs, mask=mask, other=0.0)
            acc += vals
            cnt += mask.to(acc.dtype)

    # acc/cnt accumulated across all loop tiles covering the full adaptive cell.
    # Reduce the whole tile to the single scalar output value, then ReLU.
    full_sum = tl.sum(acc)
    full_cnt = tl.sum(cnt)
    scalar_avg = full_sum / full_cnt
    scalar_avg = tl.maximum(scalar_avg, tl.zeros_like(scalar_avg))
    out_base = OUT + (n * C + c) * OH * OW + oh * OW + ow
    tl.store(out_base, scalar_avg)


def _npow2(v):
    # smallest power of two >= v, using integer bit ops only (no min/max builtins)
    v = int(v)
    if v <= 1:
        return 1
    r = 1
    b = 1
    while b < v:
        b = b << 1
    r = b
    return r


def _cap1024(v):
    # clamp to [1, 1024] without min/max builtins
    if v < 1:
        return 1
    if v > 1024:
        return 1024
    return v


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        if isinstance(output_size, (tuple, list)):
            self.oh = int(output_size[0])
            self.ow = int(output_size[1])
        else:
            self.oh = int(output_size)
            self.ow = int(output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, H, W = x.shape
        OH = self.oh
        OW = self.ow

        # max adaptive cell dimensions
        max_ih = (H + OH - 1) // OH
        max_iw = (W + OW - 1) // OW
        BLOCK_IH = _cap1024(_npow2(max_ih))
        BLOCK_IW = _cap1024(_npow2(max_iw))

        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        total = N * C * OH * OW
        grid = (total,)
        _adaptive_avgpool2d_relu_kernel[grid](
            x, out,
            N, C, H, W, OH, OW,
            BLOCK_IH=BLOCK_IH, BLOCK_IW=BLOCK_IW,
        )
        return out
