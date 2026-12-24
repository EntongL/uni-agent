import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    x_ptr,
    t1_ptr,
    t2_ptr,
    out_ptr,
    divisor,
    c_in,
    c_out,
    spatial,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < c_out * spatial

    oc = offs // spatial
    sp = offs % spatial

    # x part: oc in [0, c_in)
    x_valid = oc < c_in
    xb = tl.where(x_valid, oc, 0)
    xv = tl.load(x_ptr + xb * spatial + sp, mask=x_valid & mask, other=0.0)
    xv = xv / divisor

    # t1 part: oc in [c_in, c_in + c1)
    c1 = c_out - c_in
    t1_valid = (oc >= c_in) & (oc < c_in + c1)
    t1c = tl.where(t1_valid, oc - c_in, 0)
    t1v = tl.load(t1_ptr + t1c, mask=t1_valid & mask, other=0.0)

    # t2 part: oc in [c_in + c1, c_out)
    t2_valid = oc >= (c_in + c1)
    t2c = tl.where(t2_valid, oc - (c_in + c1), 0)
    t2v = tl.load(t2_ptr + t2c, mask=t2_valid & mask, other=0.0)

    res = tl.where(x_valid, xv, tl.where(t1_valid, t1v, t2v))
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        B, C_in, H, W = x.shape
        spatial = C_in * H * W
        c1 = self.channels - C_in
        c2 = self.channels - C_in
        c_out = C_in + c1 + c2
        out = torch.empty((B, c_out, H, W), device=x.device, dtype=x.dtype)

        flat = out.view(B, c_out * spatial)
        x_flat = x.view(B, spatial)

        BLOCK = 256
        grid = (triton.cdiv(c_out * spatial, BLOCK),)
        for b in range(B):
            _div_cat_kernel[grid](
                x_flat[b],
                self.tensor1,
                self.tensor2,
                flat[b],
                self.divisor,
                C_in,
                c_out,
                spatial,
                BLOCK=BLOCK,
            )
        return out
