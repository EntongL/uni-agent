import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _pad_where_kernel(x_ptr, out_ptr,
                      H, W, H2, W2,
                      tl_const,
                      BC: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr):
    n = tl.program_id(0)
    ch = tl.program_id(1)
    bh = tl.program_id(2)
    bw = tl.program_id(3)

    h2 = bh * BH + tl.arange(0, BH)
    w2 = bw * BW + tl.arange(0, BW)
    c = ch * BC + tl.arange(0, BC)
    h2e = h2[:, None]
    w2e = w2[None, :]
    c_e = c[None, None, :]

    w_in = w2e - 1
    h_in = h2e - 1
    inside = (h_in >= 0) & (h_in < H) & (w_in >= 0) & (w_in < W)

    x_off = ((n * tl_const + c) * H + h_in) * W + w_in
    val = tl.load(x_ptr + x_off, mask=inside, other=tl_const)
    val = tl.where(inside, val, tl_const)

    # channel-sum over C at each (h2, w2) -> the broadcast where-condition
    chan_sum = tl.zeros((BH, BW), dtype=x_ptr.dtype.element_ty)
    for cc_i in tl.static_range(tl_const):
        ci = ch * BC + cc_i
        ci_off = ((n * tl_const + ci) * H + h_in) * W + w_in
        vv = tl.load(x_ptr + ci_off, mask=inside, other=tl_const)
        vv = tl.where(inside, vv, tl_const)
        chan_sum += vv

    cond = (chan_sum / tl_const) > 0.5
    cond_e = cond[None, :, :]
    out = tl.where(cond_e, val * 2.0, val / 2.0)

    out_off = ((n * tl_const + c) * H2 + h2e) * W2 + w2e
    tl.store(out_ptr + out_off, out)


class ModelNew(nn.Module):
    def __init__(self, where_condition, pad_size, constant_value):
        super().__init__()
        self.pad = nn.ConstantPad2d(pad_size, constant_value)
        self.where_condition = where_condition
        self.pad_size = pad_size
        self.constant_value = constant_value

    def forward(self, x):
        padded = self.pad(x)
        out = torch.empty_like(padded)
        N, C, H2, W2 = padded.shape
        BC, BH, BW = 1, 32, 32
        grid = (N, triton.cdiv(C, BC), triton.cdiv(H2, BH), triton.cdiv(W2, BW))
        _pad_where_kernel[grid](
            x, out,
            H2 - 2, W2 - 2, H2, W2,
            self.constant_value,
            BC=BC, BH=BH, BW=BW,
        )
        return out
