import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad2d_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    pad_l, pad_r, pad_t, pad_b,
    value,
    BLOCK: tl.constexpr,
):
    # out shape: [N, C, H + pad_t + pad_b, W + pad_l + pad_r]
    out_h = H + pad_t + pad_b
    out_w = W + pad_l + pad_r
    total = N * C * out_h * out_w
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    # linear index in output
    ow = offs % out_w
    oh = (offs // out_w) % out_h
    nc = offs // (out_h * out_w)
    c = nc % C
    n = nc // C
    # map to input coords
    ih = oh - pad_t
    iw = ow - pad_l
    in_mask = mask & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
    in_idx = ((n * C + c) * H + ih) * W + iw
    val = tl.load(x_ptr + in_idx, mask=in_mask, other=value)
    tl.store(out_ptr + offs, val, mask=mask)


@triton.jit
def _any_kernel(out_ptr, result_ptr, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    val = tl.load(out_ptr + offs, mask=mask, other=0)
    local = tl.max(tl.abs(val))
    tl.atomic_max(result_ptr, local)


class ModelNew(nn.Module):
    def __init__(self, value, pad_width):
        super().__init__()
        self.value = value
        self.pad_width = pad_width

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        pad_l, pad_r, pad_t, pad_b = self.pad_width
        out_h = H + pad_t + pad_b
        out_w = W + pad_l + pad_r
        out = torch.empty((N, C, out_h, out_w), dtype=x.dtype, device=x.device)
        total = N * C * out_h * out_w
        BLOCK = 256
        grid = (triton.cdiv(total, BLOCK),)
        _pad2d_kernel[grid](
            x, out, N, C, H, W,
            pad_l, pad_r, pad_t, pad_b,
            self.value,
            BLOCK=BLOCK,
        )
        result = torch.zeros(1, dtype=torch.int32, device=x.device)
        _any_kernel[(1,)](out, result, total, BLOCK=BLOCK)
        return result[0].to(torch.bool)
