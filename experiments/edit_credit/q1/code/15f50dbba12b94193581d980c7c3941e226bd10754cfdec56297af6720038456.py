import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(
    X, OUT,
    B, C, H, W,
    SB, SC, SH, SW,
    N,
    NUM_PROGS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # Softmax over the C (dim1) axis.  Each program handles one (b, h, w)
    # column; the C values are gathered at base + c*SC (SC == 1, contiguous).
    # A single flat grid of NUM_PROGS programs loops over the B*H*W columns
    # so the launch count never depends on the (potentially large) tensor size.
    offs_c = tl.arange(0, BLOCK_SIZE)
    mask_c = offs_c < C

    for col in range(tl.program_id(0), N, NUM_PROGS):
        w = col % W
        t = col // W
        h = t % H
        b = t // H
        base = b * SB + h * SH + w * SW
        x = tl.load(X + base + offs_c * SC, mask=mask_c, other=float("-inf"))

        # tanh(x) = (e^{2x} - 1) / (e^{2x} + 1)
        e2 = tl.exp(2.0 * x)
        tanh_x = (e2 - 1.0) / (e2 + 1.0)

        mx = tl.max(tanh_x, 0)
        e = tl.exp(tanh_x - mx)
        denom = tl.sum(e, 0)
        out = e / denom

        tl.store(OUT + base + offs_c * SC, out, mask=mask_c)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        sh = x.shape
        S = x.stride()
        B, C, H, W = sh
        out = torch.empty_like(x)
        NUM_PROGS = 256
        BLOCK_SIZE = triton.next_power_of_2(C)
        _tanh_softmax_kernel[(NUM_PROGS,)](
            x, out,
            B, C, H, W,
            S[0], S[1], S[2], S[3],
            B * H * W,
            NUM_PROGS=NUM_PROGS,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
