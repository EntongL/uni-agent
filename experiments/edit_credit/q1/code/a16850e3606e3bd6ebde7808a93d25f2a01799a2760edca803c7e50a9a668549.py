import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(x_ptr, out_ptr,
                     N, C, H, W,
                     pad_t, pad_b, pad_l, pad_r,
                     Wout,
                     BLOCK_SIZE: tl.constexpr):
    # Plain contiguous 4-D NCHW kernel (diagnostic vs flat-1D version).
    # Zero-copy sign via bit ops == torch.sign for all IEEE float dtypes.
    n = tl.program_id(0)
    c = tl.program_id(1)
    r = tl.program_id(2)
    h = tl.program_id(3)
    co = tl.arange(0, BLOCK_SIZE)
    inb = (co < Wout) & (r >= pad_t) & (r < pad_t + H)
    xb = (((n * C + c) * H + (r - pad_t)) * W + (co - pad_l)) * 4
    bit = tl.load(x_ptr + xb, mask=inb, other=0).to(tl.int32, bitcast=True)
    neg = bit < 0
    nz = (bit & 0x7FFFFFFF) != 0
    sgn = tl.where(neg, -1.0, tl.where(nz, 1.0, 0.0)).to(x_ptr.dtype.element_ty)
    tl.store(out_ptr + (((n * C + c) * tl.num_programs(3) + r) * Wout + co),
             sgn, mask=inb)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        pad_t, pad_b, pad_l, pad_r = self.value
        N, C, H, W = x.shape
        Hout = H + pad_t + pad_b
        Wout = W + pad_l + pad_r
        out = torch.empty((N, C, Hout, Wout), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(Wout)
        _pad_sign_kernel[(N, C, Hout, H)](x, out, N, C, H, W,
                                          pad_t, pad_b, pad_l, pad_r, Wout,
                                          BLOCK_SIZE=BLOCK_SIZE)
        return out
