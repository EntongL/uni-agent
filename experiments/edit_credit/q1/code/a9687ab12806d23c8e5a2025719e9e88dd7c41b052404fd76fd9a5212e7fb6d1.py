import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hs_avgpool1d_kernel(
    x_ptr, out_ptr,
    B, C, L, out_len,
    HALF,
    KC: tl.constexpr, SC: tl.constexpr,
    BL: tl.constexpr,
):
    # Fused Hardshrink -> AvgPool1d.  One 1D flat grid of BL contiguous
    # output slots (row-major over (b,c,i)).  Each program computes the
    # hardshrink-then-window-mean for its whole row slice over the valid
    # window, matching nn.AvgPool1d(include_pad=False).  Flat grid =
    # B*C*out_len // BL <= 65535 (BL <= 32 for these shapes).
    pid = tl.program_id(0)
    slot = pid * BL + tl.arange(0, BL)

    i = slot % out_len
    row0 = slot // out_len

    offs = tl.arange(0, KC)
    pos = i[:, None] + offs[None, :] * SC
    valid = (pos >= 0) & (pos < L)

    xp = x_ptr + row0[:, None] * L + pos
    x = tl.load(xp, mask=valid, other=0.0).to(tl.float32)
    hv = tl.where(tl.abs(x) > HALF, x, 0.0)
    acc = tl.sum(hv, 1)
    denom = tl.sum(valid.to(tl.float32), 1)
    res = acc / tl.where(denom > 0, denom, 1.0)
    tl.store(out_ptr + slot, res.to(x.dtype))


class ModelNew(nn.Module):
    def __init__(self, hardshrink_lambda, kernel_size, stride):
        super().__init__()
        self.lambd = float(hardshrink_lambda)
        self.K = int(kernel_size)
        self.S = int(stride)
        self.HALF = float(abs(self.lambd))

    def forward(self, x):
        B, C, L = x.shape
        K = self.K
        S = self.S
        out_len = (L - K) // S + 1
        out = torch.empty((B, C, out_len), device=x.device, dtype=x.dtype)
        HALF = self.HALF
        BL = 16
        total = B * C * out_len
        nprog = triton.cdiv(total, BL)
        _hs_avgpool1d_kernel[(nprog,)](
            x, out, B, C, L, out_len, HALF, K, S, BL,
        )
        return out
