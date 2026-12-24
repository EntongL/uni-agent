import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_pad_body(Xp, OUTp, pv,
                  N, C, H, W,
                  HOUT, WOUT,
                  BLOCK_SIZE: tl.constexpr):
    # Each program = one output (n, c, hout) row, tile over width WOUT.
    row = tl.program_id(0)
    # row = ((n*C) + c) * HOUT + hout
    n = row // (C * HOUT)
    rem = row % (C * HOUT)
    c = rem // HOUT
    hout = rem % HOUT

    h_in = hout - 1
    h_valid = (hout >= 1) & (hout <= H)

    for w0 in tl.range(0, WOUT, BLOCK_SIZE):
        w_idx = w0 + tl.arange(0, BLOCK_SIZE)
        w_in = w_idx - 1
        w_valid = (w_idx >= 1) & (w_idx <= W)
        inb = (w_idx < WOUT)
        valid = (w_valid & h_valid & inb)

        src_off = ((n * C + c) * H + h_in) * W + w_in
        loadm = valid & (w_in >= 0) & (w_in < W)
        val = tl.load(Xp + src_off, mask=loadm, other=0.0)
        val = tl.exp(val)
        padv = tl.where(valid, val, tl.full((BLOCK_SIZE,), pv, val.dtype))
        tl.store(OUTp + ((n * C + c) * HOUT + hout) * WOUT + w_idx, padv,
                 mask=inb)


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

        BLOCK_SIZE = 32
        rows = N * C * HOUT
        grid = (rows,)
        _exp_pad_body[(grid,)](
            x, out, pv,
            N, C, H, W,
            HOUT, WOUT,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
