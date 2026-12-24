import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_zeropad_ln_kernel(
    x_ptr,          # [B, C, H, W] contiguous
    out_ptr,        # [B, N, M, Wout] contiguous
    a_ptr, c_ptr,   # LN affine coeff (gamma) / const (beta) [N], fp32
    B, C, H, W,
    PH, PW,         # pad_h, pad_w
    N, M, Wout,
    eps,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)

    c_off = tl.arange(0, BLOCK_N)
    h_off = tl.arange(0, BLOCK_H)
    w_off = tl.arange(0, BLOCK_W)

    h3 = h_off[:, None, None]
    w3 = w_off[None, :, None]
    c3 = c_off[None, None, :]

    # Precompute LN affine coefficients once (fp32, masked) so no unmasked loads remain.
    cv = c_off < N
    gam = tl.load(a_ptr + c_off, mask=cv, other=0.0).to(tl.float32)
    bet = tl.load(c_ptr + c_off, mask=cv, other=0.0).to(tl.float32)

    for start in tl.range(0, M, BLOCK_H):
        h_base = start + h3
        in_h = h_base - PH
        in_w = w3 - PW
        c = c3 - PH - PW

        # Bound against output dims (M, Wout, N) so the final partial tile stays in-range.
        valid = (h_base >= 0) & (h_base < M) & (in_w >= 0) & (in_w < Wout) & (c >= 0) & (c < N)
        xb = x_ptr + pid * C * H * W + c * H * W + in_h * W + in_w
        x = tl.load(xb, mask=valid, other=0.0).to(tl.float32)

        # LN statistics over the channel axis (axis 2); padded channels contribute 0
        mean = tl.sum(x, axis=2) / N
        xc = x - mean[:, :, None]
        var = tl.sum(xc * xc, axis=2) / N
        rstd = 1.0 / tl.sqrt(var + eps)

        acoef = rstd[:, :, None] * gam[None, None, :]
        bcoef = bet[None, None, :] - mean[:, :, None] * rstd[:, :, None] * gam[None, None, :]
        y = x * acoef + bcoef

        ob = out_ptr + pid * N * M * Wout + c * M * Wout + h_base * Wout + w3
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
        x = x.contiguous()
        B, C, H, W = x.shape
        n = self.n
        m = H + self.pad_top + self.pad_bottom
        w_out = W + self.pad_left + self.pad_right

        out = torch.empty((B, n, m, w_out), device=x.device, dtype=x.dtype)
        if B * m == 0:
            return out

        # affine coefficients in fp32 for stable accumulation; all integer-addressed
        # loads are masked so no unmasked NPU memory op remains.
        w32 = self.weight.float().contiguous()
        b32 = self.bias.float().contiguous()

        BLOCK_H = 4
        BLOCK_N = max(triton.next_power_of_2(n), 2)
        BLOCK_W = 16
        grid = (B * m // BLOCK_H,)
        _fused_zeropad_ln_kernel[grid](
            x, out, w32, b32,
            B, C, H, W,
            self.pad_top, self.pad_left,
            n, m, w_out,
            self.eps,
            BLOCK_H=BLOCK_H,
            BLOCK_N=BLOCK_N,
            BLOCK_W=BLOCK_W,
            maxnreg=128,
        )
        return out
