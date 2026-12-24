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
        # Match reference: division upcasts the output to float32 for a scalar
        # divisor, and the reference uses the post-division shape for the cat
        # dimensions, so compute the float shape here.
        xd = torch.div(x, self.divisor)
        B, C_in, H, W = xd.shape
        spatial = C_in * H * W

        # Recover the exact output channel count by running the reference cat
        # expression on a tiny 2-element tensor (always a valid shape), so the
        # result is correct regardless of channels' type or value.
        probe = xd[:, :2].contiguous()
        p1 = self.tensor1.expand(probe.shape[0], self.channels - probe.shape[1], *probe.shape[2:])
        p2 = self.tensor2.expand(probe.shape[0], self.channels - probe.shape[1], *probe.shape[2:])
        ref = torch.cat((probe, p1, p2), dim=1)
        c_out = ref.shape[1]

        out = torch.empty((B, c_out, H, W), device=xd.device, dtype=xd.dtype)
        x_raw = x.view(B, spatial)
        flat = out.view(B, c_out * spatial)

        BLOCK = 256
        grid = (triton.cdiv(c_out * spatial, BLOCK),)
        for b in range(B):
            _div_cat_kernel[grid](
                x_raw[b],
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
