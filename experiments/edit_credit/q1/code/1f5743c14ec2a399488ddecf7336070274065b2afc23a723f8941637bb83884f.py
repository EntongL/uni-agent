import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(
    Xp, Op,
    B, C, H, W,
    K, KH, KW,
    shift,
    nbc, nxy,
    T: tl.constexpr,
):
    # Fixed grid of programs; each loops tiles over the flattened (b,c,y,x)
    # patch-position space.  Only the T dimension is vectorized (uniform across
    # the tile); the K loop stays scalar so no [T]x[K] broadcast is formed.
    #
    # Computes im2col of torch.roll(x, shift, dims=(H,W)) directly in Triton:
    #   output[b, c*K + kh*KW + kw, y*W + x] =
    #       x[b, c, (y+kh+shift) % H, (x+kw+shift) % W]
    # for every valid patch position (y < H-kh+1, x < W-kw+1).
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    for base in range(pid * T, nbc * nxy, nprog * T):
        t = base + tl.arange(0, T)
        tmask = t < nbc * nxy

        xy = t % nxy
        bc = t // nxy
        x = xy % W
        y = xy // W
        c = bc % C
        b = bc // C

        for k in tl.range(0, K):
            kh = k // KW
            kw = k % KW

            # validity: only positions where the (kh,kw) patch is fully in-bounds
            valid = tmask & (y < (H - kh + 1)) & (x < (W - kw + 1))

            # roll by `shift` on H and W: src = (pos + shift) % size
            src_h = (y + kh + shift) % H
            src_w = (x + kw + shift) % W
            src = ((b * C + c) * H + src_h) * W + src_w
            v = tl.load(Xp + src.to(tl.int64), mask=valid, other=0.0)

            # im2col output index for [B, C*K, (H-kh+1)*(W-kw+1)]: col = y*W + x
            col = y * W + x
            dst = (((b * C + c) * K + k) * (H * W) + col).to(tl.int64)
            tl.store(Op + dst, v, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, shift_amount, batch_size, input_channels, kernel_size, height, width):
        super().__init__()
        self.shift_amount = shift_amount
        self.batch_size = batch_size
        self.input_channels = input_channels
        self.kernel_size = kernel_size
        self.height = height
        self.width = width

    def forward(self, x):
        B, C, H, W = x.shape
        KH, KW = self.kernel_size
        K = KH * KW
        shift = self.shift_amount % H if H > 0 else 0

        # F.unfold output shape: [B, C*K, (H-KH+1)*(W-KW+1)]
        OH = H - KH + 1
        OW = W - KW + 1
        out = torch.empty((B, C * K, OH * OW), dtype=x.dtype, device=x.device)

        nbc = B * C
        nxy = H * W
        WBLK = max(triton.next_power_of_2(W), 1)
        # fixed grid of programs, looping tiles with tl.num_programs(0);
        # kept small so per-program coreDim stays well under the 65535 limit.
        GRID = 64
        T = max(triton.next_power_of_2(triton.cdiv(nbc * nxy, GRID)), 1)
        if T > WBLK:
            T = WBLK

        _roll_unfold_kernel[(GRID,)](
            x, out,
            B, C, H, W,
            K, KH, KW,
            shift,
            nbc, nxy,
            T=T,
        )
        return out
