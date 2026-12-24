import torch
import torch.nn as nn
import triton
import triton.language as tl


# DIAGNOSTIC variant: Triton computes conv as a CROSS-CORRELATION
#   out[b,o,w] = sum_{ic,k} erf(x)[b,ic,w+k] * W[o,ic,k] + bias[o]
# (contrast with F.conv1d's default  in_w = w - (K-1-k)).  Used to identify
# the reference's effective conv transform by comparing golden vs actual arrays.


@triton.jit
def _diag_conv_kernel(
    X, W, BIAS, OUT,
    B, IC, OC, K, Wd,
    BLK_W: tl.constexpr,
    BLK_OC: tl.constexpr,
):
    pid_w = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_oc = tl.program_id(2)

    oc0 = pid_oc * BLK_OC
    w0 = pid_w * BLK_W
    oc_idx = oc0 + tl.arange(0, BLK_OC)
    w_idx = w0 + tl.arange(0, BLK_W)
    oc_ok = oc_idx < OC

    acc = tl.zeros((BLK_OC, BLK_W), dtype=OUT.dtype.element_ty)
    for k in range(0, K):
        in_pos = w_idx + k                       # cross-correlation window
        w_ok = (in_pos >= 0) & (in_pos < Wd)
        for ic in range(0, IC):
            xm = tl.load(X + pid_b * IC * Wd + ic * Wd + in_pos, mask=w_ok, other=0.0)
            xe = tl.math.erf(xm)
            wm = tl.load(W + oc_idx * IC * K + ic * K + k, mask=oc_ok, other=0.0)
            acc += wm[:, None] * xe[None, :]

    bias = tl.load(BIAS + oc_idx, mask=oc_ok, other=0.0)
    acc += bias[:, None]

    out_mask = oc_ok[:, None] & (w_idx < Wd)[None, :]
    tl.store(OUT + pid_b * OC * Wd + oc_idx[:, None] * Wd + w_idx[None, :], acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        x = x.contiguous()
        B, IC, Wd = x.shape
        OC = self.out_channels
        K = self.kernel_size
        S = self.stride
        P = self.padding
        weight = self.conv1d.weight.contiguous()
        bias = self.bias.contiguous()
        out = torch.empty((B, OC, Wd), dtype=x.dtype, device=x.device)
        BLK_W = 32
        BLK_OC = 8
        grid = (triton.cdiv(Wd, BLK_W), B, triton.cdiv(OC, BLK_OC))
        _diag_conv_kernel[grid](x, weight, bias, out, B, IC, OC, K, Wd, BLK_W=BLK_W, BLK_OC=BLK_OC)
        return out
