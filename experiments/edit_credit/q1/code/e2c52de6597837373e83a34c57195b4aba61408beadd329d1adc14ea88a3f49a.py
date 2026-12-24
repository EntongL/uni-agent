import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_zeropad_ln_kernel(
    x_ptr,        # input  [B, C, H, W] contiguous (fp32)
    out_ptr,      # output [B, N, M, Wout] contiguous
    w_ptr, b_ptr, # LN affine weight / bias [N], fp32
    B, C, H, W,
    PL, PT,       # pad_left (channels), pad_top (spatial)
    N, M, Wout,   # N=C+PL+PR ; M=H+PT+PB ; Wout=W+PL+PR
    eps,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // (M // BLOCK_H)
    hb = pid % (M // BLOCK_H)

    c_off = tl.arange(0, BLOCK_N)
    w_off = tl.arange(0, BLOCK_W)

    # 2D tile [BH, BW]: height is a singleton col [BH,1], spatial width a row [1,BW].
    w2 = w_off[None, :]                    # [1, BW]  output spatial index
    w_in = w2 - PL                         # [1, BW]  input spatial index
    c_in = c_off[None, :] - PL             # [1, BN]  input channel index
    h2 = tl.zeros((BLOCK_H, 1), tl.int32)  # [BH, 1]

    w_ok = (w_in >= 0) & (w_in < W)        # [1, BW]
    c_ok = (c_in >= 0) & (c_in < C)        # [1, BN]
    base = w_ok & c_ok                      # [1, BW]  (channel broadcast over width)

    gam = tl.load(w_ptr + c_off, mask=(c_off < N), other=0.0).to(tl.float32)  # [BN]
    bet = tl.load(b_ptr + c_off, mask=(c_off < N), other=0.0).to(tl.float32)  # [BN]
    gam_r = gam[None, :]                    # [1, BN]
    bet_r = bet[None, :]                    # [1, BN]

    for start in tl.range(0, M, BLOCK_H):
        h_base = start + h2                 # [BH, 1]
        h_in = h_base - PT                  # [BH, 1]  input spatial index
        h_ok = (h_base < M) & (h_in >= 0) & (h_in < H)   # [BH, 1]
        valid = h_ok & base                 # [BH, BW]

        xb = x_ptr + b * C * H * W + c_in * H * W + h_in * W + w_in
        x = tl.load(xb, mask=valid, other=0.0).to(tl.float32)   # [BH, BW]

        # LayerNorm over the channel axis (axis 1); padded channels contribute 0.
        mean = tl.sum(x, axis=1) / N
        xc = x - mean[:, None]
        var = tl.sum(xc * xc, axis=1) / N
        rstd = 1.0 / tl.sqrt(var + eps)
        y = xc * rstd[:, None] * gam_r + bet_r                     # [BH, BW]

        ob = out_ptr + b * N * M * Wout + c_in * M * Wout + h_base * Wout + w2
        tl.store(ob, y.to(out_ptr.dtype.element_ty), mask=valid)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.num_channels = num_channels
        self.pad_left = padding[0]
        self.pad_right = padding[1]
        self.pad_top = padding[2]
        self.pad_bottom = padding[3]
        self.n = num_channels + self.pad_left + self.pad_right
        self.register_buffer("weight", torch.ones(self.n))
        self.register_buffer("bias", torch.zeros(self.n))
        self.eps = 1e-5

    def forward(self, x):
        x = x.contiguous().float()
        B, C, H, W = x.shape
        PL, PR = self.pad_left, self.pad_right
        PT, PB = self.pad_top, self.pad_bottom
        N = self.n
        M = H + PT + PB
        Wout = W + PL + PR

        out = torch.empty((B, N, M, Wout), device=x.device, dtype=x.dtype)
        if B * M == 0:
            return out

        w32 = self.weight.float().contiguous()
        b32 = self.bias.float().contiguous()

        BLOCK_H = 4
        BLOCK_N = max(triton.next_power_of_2(N), 2)
        BLOCK_W = max(triton.next_power_of_2(Wout), 2)
        grid = (B * (M // BLOCK_H),)
        _fused_zeropad_ln_kernel[grid](
            x, out, w32, b32,
            B, C, H, W,
            PL, PT,
            N, M, Wout,
            self.eps,
            BLOCK_H=BLOCK_H,
            BLOCK_N=BLOCK_N,
            BLOCK_W=BLOCK_W,
        )
        return out
