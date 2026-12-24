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
    n_t1,
    n_t2,
    total,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    x_per_batch = c_in * hw
    out_per_batch = c_out * hw
    cols = tl.arange(0, BLOCK)

    for base in range(pid, total, nprog):
        b = base // out_per_batch
        r = base % out_per_batch
        oc = r // hw
        sp = r % hw

        # x part: oc in [0, c_in)
        x_valid = oc < c_in
        xb = tl.where(x_valid, oc, 0)
        xaddr = b * x_per_batch + xb * hw + sp + cols
        xv = tl.load(x_ptr + xaddr)
        xv = xv / divisor

        # t1 part: oc in [c_in, c_in + c1)
        t1_valid = (oc >= c_in) & (oc < c_in + c1)
        t1c = tl.where(t1_valid, oc - c_in, 0)
        t1c = tl.minimum(t1c, n_t1 - 1)
        t1v = tl.load(t1_ptr + t1c)

        # t2 part: oc in [c_in + c1, c_out)
        t2_valid = oc >= (c_in + c1)
        t2c = tl.where(t2_valid, oc - (c_in + c1), 0)
        t2c = tl.minimum(t2c, n_t2 - 1)
        t2v = tl.load(t2_ptr + t2c)

        res = tl.where(x_valid, xv, tl.where(t1_valid, t1v, t2v))
        tl.store(out_ptr + base + cols, res)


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

        # One program per (batch, output-channel) row; BLOCK spans one row.
        BLOCK = 256
        total = B * c_out
        _div_cat_kernel[(total,)](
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
            self.tensor1.numel(),
            self.tensor2.numel(),
            total,
            BLOCK=BLOCK,
        )
        return out
