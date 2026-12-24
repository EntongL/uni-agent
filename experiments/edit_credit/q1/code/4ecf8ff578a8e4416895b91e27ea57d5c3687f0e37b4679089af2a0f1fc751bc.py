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
    hw,
    n_t1,
    n_t2,
    x_elems,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < c_out * hw

    oc = offs // hw
    sp = offs % hw

    # x part: oc in [0, c_in)
    x_valid = oc < c_in
    xb = tl.where(x_valid, oc, 0)
    xaddr = xb * hw + sp
    xaddr = tl.minimum(xaddr, x_elems - 1)
    xv = tl.load(x_ptr + xaddr, mask=mask, other=0.0)
    xv = xv / divisor

    # t1 part: oc in [c_in, c_in + c1)
    c1 = c_out - c_in
    t1_valid = (oc >= c_in) & (oc < c_in + c1)
    t1c = tl.where(t1_valid, oc - c_in, 0)
    t1c = tl.minimum(t1c, n_t1 - 1)
    t1v = tl.load(t1_ptr + t1c, mask=mask, other=0.0)

    # t2 part: oc in [c_in + c1, c_out)
    t2_valid = oc >= (c_in + c1)
    t2c = tl.where(t2_valid, oc - (c_in + c1), 0)
    t2c = tl.minimum(t2c, n_t2 - 1)
    t2v = tl.load(t2_ptr + t2c, mask=mask, other=0.0)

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
        hw = H * W

        # Reference output channel count:
        #   C_in + (channels - C_in) + (channels - C_in) = 2*channels - C_in
        c_out = 2 * int(self.channels) - C_in
        out = torch.empty((B, c_out, H, W), device=x.device, dtype=x.dtype)

        BLOCK = 256
        grid = (triton.cdiv(c_out * hw, BLOCK),)
        for b in range(B):
            _div_cat_kernel[grid](
                x[b],
                self.tensor1,
                self.tensor2,
                out[b],
                self.divisor,
                C_in,
                c_out,
                hw,
                self.tensor1.numel(),
                self.tensor2.numel(),
                C_in * hw,
                BLOCK=BLOCK,
            )
        return out
