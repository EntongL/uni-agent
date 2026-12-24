import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_unfold_kernel(
    X, Y,
    H, W, KH, KW,
    OUT_C, OUT_H, OUT_W,
    NC, C,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = NC * OUT_C * OUT_H * OUT_W
    for start in range(pid * BLOCK, total, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total

        rem = offs
        out_w = rem % OUT_W
        rem2 = rem // OUT_W
        out_h = rem2 % OUT_H
        rem3 = rem2 // OUT_H
        out_c = rem3 % OUT_C
        nc = rem3 // OUT_C

        # nc = n*C + c  -> input channel c, batch n
        c = nc % C
        n = nc // C

        # out_c = i*KW + j  where i in [0,KH), j in [0,KW)
        i = out_c // KW
        j = out_c % KW

        # Spatial window offsets in the input (per channel)
        sj = (out_h + i) * W + (out_w + j)

        base = n * C * (H * W) + c * (H * W)
        x = tl.load(X + base + sj, mask=mask, other=0.0)
        y = tl.cos(x)
        tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        self.feature_dim = feature_dim

    def forward(self, x):
        fd = self.feature_dim
        if torch.is_tensor(fd):
            fd = fd.item()
        if isinstance(fd, (int,)):
            KH = KW = int(fd)
        else:
            KH, KW = int(fd[0]), int(fd[1])
        x = x.contiguous()
        N, C, H, W = x.shape
        OUT_C = KH * KW
        OUT_H = H - KH + 1
        OUT_W = W - KW + 1
        out = torch.empty((N, C, OUT_C, OUT_H, OUT_W), device=x.device, dtype=x.dtype)
        total = N * C * OUT_C * OUT_H * OUT_W
        BLOCK = 256
        grid = (256,)
        _cos_unfold_kernel[grid](
            x, out,
            H, W, KH, KW,
            OUT_C, OUT_H, OUT_W,
            N * C,
            C,
            BLOCK=BLOCK,
        )
        return out.view(N, C * OUT_C, OUT_H * OUT_W)
