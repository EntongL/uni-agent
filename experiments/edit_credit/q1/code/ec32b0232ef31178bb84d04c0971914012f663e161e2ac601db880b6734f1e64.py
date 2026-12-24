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
    B,
    c_in,
    c_out,
    hw,
    c1,
    x_elems,
    total,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    x_elems_per_batch = c_in * hw
    out_elems_per_batch = c_out * hw

    for base in range(pid, total, nprog):
        b = base // out_elems_per_batch
        r = base % out_elems_per_batch
        oc = r // hw
        sp = r % hw

        # x part: oc in [0, c_in)
        x_valid = oc < c_in
        xb = tl.where(x_valid, oc, 0)
        xaddr = b * x_elems_per_batch + xb * hw + sp
        xaddr = tl.minimum(xaddr, x_elems - 1)
        xv = tl.load(x_ptr + xaddr, other=0.0)
        xv = xv / divisor

        # t1 part: oc in [c_in, c_in + c1)
        t1_valid = (oc >= c_in) & (oc < c_in + c1)
        t1c = tl.where(t1_valid, oc - c_in, 0)
        t1v = tl.load(t1_ptr + t1c, other=0.0)

        # t2 part: oc in [c_in + c1, c_out)
        t2_valid = oc >= (c_in + c1)
        t2c = tl.where(t2_valid, oc - (c_in + c1), 0)
        t2v = tl.load(t2_ptr + t2c, other=0.0)

        res = tl.where(x_valid, xv, tl.where(t1_valid, t1v, t2v))
        tl.store(out_ptr + base, res)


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
        c1 = c_out - C_in
        out = torch.empty((B, c_out, H, W), device=x.device, dtype=x.dtype)

        total = B * c_out * hw
        BLOCK = 256
        _div_cat_kernel[(256,)](
            x,
            self.tensor1,
            self.tensor2,
            out,
            self.divisor,
            B,
            C_in,
            c_out,
            hw,
            c1,
            B * C_in * hw,
            total,
            BLOCK=BLOCK,
        )
        return out
