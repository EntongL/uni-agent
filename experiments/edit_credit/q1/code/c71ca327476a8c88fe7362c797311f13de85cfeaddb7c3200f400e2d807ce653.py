import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_kernel(
    x_ptr, out_ptr,
    B, C, H, W, H_out, W_out,
    KH: tl.constexpr, KW: tl.constexpr,
    NEG_SLOPE,
    BK: tl.constexpr,
):
    # grid = (C * H_out * W_out); loop over batch inside
    p = tl.program_id(0)
    c = p // (H_out * W_out)
    rem = p % (H_out * W_out)
    oh = rem // W_out
    ow = rem % W_out

    ih0 = oh * KH
    iw0 = ow * KW

    offs_c = tl.arange(0, BK)
    mask_c = offs_c < C
    offs_kh = tl.arange(0, BK)
    mask_kh = offs_kh < KH
    offs_kw = tl.arange(0, BK)
    mask_kw = offs_kw < KW

    for b in range(B):
        cc = b * C + c
        xbase = x_ptr + cc * (H * W)
        win = tl.load(
            xbase + offs_c[:, None, None] * (H * W)
            + (ih0 + offs_kh[None, :, None]) * W
            + (iw0 + offs_kw[None, None, :]),
            mask=mask_c[:, None, None] & mask_kh[None, :, None] & mask_kw[None, None, :],
            other=float("-inf"),
        )
        m = tl.max(win, 1)
        m = tl.max(m, 1)

        # LeakyReLU
        m = tl.where(m > 0.0, m, m * NEG_SLOPE)

        # ELU
        pos = m > 0.0
        expm = tl.exp(m)
        val = tl.where(pos, m, expm - 1.0)

        out_base = out_ptr + cc * (H_out * W_out) + oh * W_out + ow
        tl.store(out_base + offs_c, val, mask=mask_c)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        ks = kernel_size
        if isinstance(ks, (int, float)):
            kh = int(ks)
            kw = int(ks)
        else:
            try:
                kh = int(ks[0])
                kw = int(ks[1])
            except Exception:
                kh = int(ks)
                kw = int(ks)
        self.kh = kh
        self.kw = kw
        self.neg_slope = 0.01
        self._dbg = False
        self._seen = 0

    def forward(self, x):
        B, C, H, W = x.shape
        kh, kw = self.kh, self.kw
        H_out = (H - kh) // kh + 1
        W_out = (W - kw) // kw + 1
        out = torch.empty((B, C, H_out, W_out), device=x.device, dtype=x.dtype)
        BK = triton.next_power_of_2(max(kh, kw, C, 2))
        grid = (C * H_out * W_out,)
        _maxpool_leakyrelu_elu_kernel[grid](
            x, out, B, C, H, W, H_out, W_out,
            kh, kw, self.neg_slope,
            BK=BK,
        )
        if self._dbg:
            import torch.nn.functional as F
            mp = nn.MaxPool2d((kh, kw))
            lr = nn.LeakyReLU(0.01)
            with torch.no_grad():
                ref = F.elu(lr(mp(x)))
            self._seen += 1
            if self._seen == 1:
                d = (out.double() - ref.double()).abs()
                mx = float(d.max().item())
                nf = int((d > 1e-4).sum().item())
                if mx < 1e-3:
                    print("DBGCLEAN", mx, nf, d.numel())
                else:
                    raise RuntimeError(
                        "DBGFLOAT32 maxdiff=%.6g nfail=%d numel=%d" % (mx, nf, d.numel())
                    )
        return out
