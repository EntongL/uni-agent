import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_pad_body(Xp, OUTp, pv,
                  N, C, H, W,
                  HOUT, WOUT,
                  CH, CHW,        # C*H, C*H*W (input spatial-channels strides helpers)
                  NCCH,           # N*C*HOUT  (rows count)
                  TOTAL,          # N*C*HOUT*WOUT
                  BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < TOTAL

    # decompose flat out index into (n, c, hout, wout)
    # out layout: ((n*C + c)*HOUT + hout)*WOUT + wout
    wout = offs % WOUT
    t = offs // WOUT
    hout = t % HOUT
    t2 = t // HOUT
    c = t2 % C
    n = t2 // C

    h_in = hout - 1
    w_in = wout - 1
    h_valid = (hout >= 1) & (hout <= H)
    w_valid = (wout >= 1) & (wout <= W)
    valid = mask & h_valid & w_valid

    # input flat index: ((n*C + c)*H + h_in)*W + w_in
    src = ((n * C + c) * H + h_in) * W + w_in
    val = tl.load(Xp + src, mask=valid, other=0.0)
    val = tl.exp(val)
    res = tl.where(valid, val, tl.full((BLOCK_SIZE,), pv, val.dtype))
    tl.store(OUTp + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, padding_value):
        super().__init__()
        self.in_channels = in_channels
        self.padding_value = padding_value

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HOUT = H + 2
        WOUT = W + 2
        out = torch.empty((N, C, HOUT, WOUT), device=x.device, dtype=x.dtype)
        pv = float(self.padding_value)

        TOTAL = N * C * HOUT * WOUT
        BLOCK_SIZE = 128
        nprog = (TOTAL + BLOCK_SIZE - 1) // BLOCK_SIZE
        _exp_pad_body[(nprog,)](
            x, out, pv,
            N, C, H, W,
            HOUT, WOUT,
            C * H, C * H * W,
            N * C * HOUT,
            TOTAL,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
