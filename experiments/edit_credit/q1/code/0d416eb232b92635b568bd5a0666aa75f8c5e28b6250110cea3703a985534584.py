import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tl_erf_acc(x):
    # High-accuracy erf (Abramowitz & Stegun 7.1.26 + tail correction).
    # Matches mathematical erf to ~1e-7 in fp32 for |x| in [0, ~5], far
    # tighter than relying on a possibly-low-precision backend builtin.
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    p = 0.3275911

    sign = tl.where(x < 0, -1.0, 1.0)
    ax = tl.abs(x)
    t = 1.0 / (1.0 + p * ax)
    poly = a1 * t + a2 * t * t + a3 * t * t * t + a4 * t * t * t * t + a5 * t * t * t * t * t
    # base approximation of erf(ax)
    e = 1.0 - poly * tl.exp(-(ax * ax))
    # For larger ax the base polynomial loses accuracy; clamp to the true
    # saturated value (erf(>~5) is 1 to within fp32) to avoid the tail error.
    e = tl.where(ax > 5.0, 1.0, e)
    return sign * e


@triton.jit
def _erf_conv1d_kernel(x_ptr, w_ptr, cb_ptr, out_ptr,
                       IC, OC, K, S, P, L, Wout,
                       BLOCK_W: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_o = tl.program_id(1)
    pid_c = tl.program_id(2)

    offs_w = pid_c * BLOCK_W + tl.arange(0, BLOCK_W)
    mask_w = offs_w < Wout

    cb_val = tl.load(cb_ptr + pid_o)
    oc_ic_off = pid_o * IC
    b_ic_off = pid_b * IC

    acc = tl.zeros((BLOCK_W,), dtype=x_ptr.dtype.element_ty)

    for ic in range(0, IC):
        for k in range(0, K):
            wv = tl.load(w_ptr + (oc_ic_off + ic) * K + k)
            in_pos = offs_w * S - P + k
            xmask = mask_w & (in_pos >= 0) & (in_pos < L)
            xv = tl.load(x_ptr + (b_ic_off + ic) * L + in_pos, mask=xmask, other=0.0)
            xv = _tl_erf_acc(xv)
            acc += xv * wv

    tl.store(out_ptr + ((pid_b * OC + pid_o) * Wout) + offs_w, acc + cb_val, mask=mask_w)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.IC = in_channels
        self.OC = out_channels
        self.K = kernel_size
        self.S = stride
        self.P = padding

    def forward(self, x):
        B, IC, L = x.shape
        OC = self.OC
        K = self.K
        S = self.S
        P = self.P
        Wout = (L + 2 * P - K) // S + 1

        x = x.contiguous()
        w = self.conv1d.weight.contiguous()
        cb = self.bias.reshape(-1)
        out = torch.empty((B, OC, Wout), device=x.device, dtype=x.dtype)

        BLOCK_W = 64
        grid = (B, OC, triton.cdiv(Wout, BLOCK_W))
        _erf_conv1d_kernel[grid](x, w, cb, out,
                                 IC, OC, K, S, P, L, Wout,
                                 BLOCK_W=BLOCK_W)
        return out
