import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zero_pad_layernorm_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, C, H, W,
    Hout, Wout,
    pT, pL,
    eps,
    C_pow2: tl.constexpr,
):
    pid = tl.program_id(0)
    hw = pid % (Hout * Wout)
    n = pid // (Hout * Wout)

    h = hw // Wout
    w = hw % Wout

    in_h = h - pT
    in_w = w - pL

    inside = (in_h >= 0) & (in_h < H) & (in_w >= 0) & (in_w < W)

    c = tl.arange(0, C_pow2)
    valid_c = c < C
    csel = valid_c & inside

    base_in = n * (C * H * W) + c * (H * W)
    vals = tl.load(x_ptr + base_in + in_h * W + in_w, mask=csel, other=0.0)

    # LayerNorm statistics over the true C channels.
    # At fully padded positions vals==0 -> mean==0, var==0, outv==bias,
    # which matches the reference (LayerNorm over zero-padded channels).
    mean = tl.sum(vals, axis=0) / C
    xc = vals - mean
    var = tl.sum(xc * xc, axis=0) / C
    rstd = 1.0 / tl.sqrt(var + eps)

    outv = xc * rstd * tl.load(w_ptr + c, mask=valid_c, other=0.0) + \
        tl.load(b_ptr + c, mask=valid_c, other=0.0)

    base_out = n * (C * Hout * Wout) + c * (Hout * Wout) + h * Wout + w
    tl.store(out_ptr + base_out, outv, mask=valid_c)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_channels)
        self.padding = nn.ZeroPad2d(padding)
        self.num_channels = num_channels
        self.eps = self.layer_norm.eps

    def forward(self, x):
        N, C, H, W = x.shape
        pL, pR, pT, pB = self.padding.padding
        Hout = H + pT + pB
        Wout = W + pL + pR

        out = torch.empty((N, C, Hout, Wout), device=x.device, dtype=x.dtype)
        C_pow2 = triton.next_power_of_2(C)

        grid = (N * Hout * Wout,)
        _zero_pad_layernorm_kernel[grid](
            x, self.layer_norm.weight, self.layer_norm.bias, out,
            N, C, H, W,
            Hout, Wout,
            pT, pL,
            self.eps,
            C_pow2,
        )
        return out
