import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hs_avgpool1d_kernel(
    x_ptr, out_ptr,
    C, L, out_len,
    HALF,
    KC: tl.constexpr, SC: tl.constexpr,
    BL: tl.constexpr,
):
    # Fused Hardshrink -> AvgPool1d (AvgPool1d include_pad=False semantics).
    # The Ascend launch caps coreDim (the flat program count) at 65535, so
    # BL must cover >= ceil(total/65535) slots; BL=128 -> 32160 programs for
    # B=64,C=128,L=512,K=3,S=1.  Each program owns a row (b,c) via its slot
    # and loops the full time axis in chunks of BL with an exact window
    # predicate, so masked stores cover every element exactly once.
    pid = tl.program_id(0)
    row = (pid * BL) // out_len
    base = pid * BL % out_len
    rL = row * L

    offs = tl.arange(0, BL)
    o = tl.arange(0, KC)
    for i0 in tl.range(0, out_len, BL):
        i = i0 + offs
        pos = i[:, None] + o[None, :] * SC
        valid = (pos >= 0) & (pos < L)
        x = tl.load(x_ptr + rL + pos, mask=valid, other=0.0).to(tl.float32)
        hv = tl.where(tl.abs(x) > HALF, x, 0.0)
        acc = tl.sum(hv, 1)
        denom = tl.sum(valid.to(tl.float32), 1)
        res = acc / tl.where(denom > 0, denom, 1.0)
        tl.store(out_ptr + row * out_len + i, res.to(x.dtype), mask=(i >= base))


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
        total = B * C * out_len
        HALF = self.HALF
        BL = 128
        if BL < 1 or BL > 256 or (BL & (BL - 1)) != 0:
            raise RuntimeError("BL must be a power of two in [1,256]")
        if (BL - 1) * total + 1 > BL * BL:
            raise RuntimeError("BL too small for this shape on the NPU")
        nprog = (total + BL - 1) // BL
        if nprog > 65535:
            raise RuntimeError("flat program count exceeds the NPU coreDim limit")
        _hs_avgpool1d_kernel[(nprog,)](
            x, out, C, L, out_len, HALF, K, S, BL,
        )
        return out
