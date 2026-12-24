import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fuse_kernel(
    X, OUT,
    N, C, H, W, Hout, Wout,
    KH, KW,
    NUM_PROGS,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    total = N * C * Hout * Wout

    offs_h = tl.arange(0, BLOCK_SIZE)
    offs_w = tl.arange(0, BLOCK_SIZE)
    mask2d = (offs_h[:, None] < KH) & (offs_w[None, :] < KW)

    for base_i in tl.range(pid, total, NUM_PROGS, num_stages=1):
        n = base_i // (C * Hout * Wout)
        rem = base_i % (C * Hout * Wout)
        c = rem // (Hout * Wout)
        rem2 = rem % (Hout * Wout)
        hi = rem2 // Wout
        wo = rem2 % Wout

        base = X + (n * C + c) * (H * W)
        in2d = base + ((hi * KH + offs_h[:, None]) * W
                       + (wo * KW + offs_w[None, :]))
        vals = tl.load(in2d, mask=mask2d, other=float("-inf"))
        mval = tl.max(vals)

        lr = tl.where(mval < 0.0, 0.01 * mval, mval)
        expv = tl.exp(lr)
        elu = tl.where(lr > 0.0, lr, expv - 1.0)

        out2d = OUT + base_i
        tl.store(out2d, elu)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

    def forward(self, x):
        N, C, H, W = x.shape
        KH, KW = self.kernel_size
        Hout = H // KH
        Wout = W // KW
        out = torch.empty((N, C, Hout, Wout), dtype=x.dtype, device=x.device)
        NUM_PROGS = 4096
        _fuse_kernel[(NUM_PROGS,)](
            x, out, N, C, H, W, Hout, Wout, KH, KW,
            NUM_PROGS, BLOCK_SIZE=32,
        )
        return out
