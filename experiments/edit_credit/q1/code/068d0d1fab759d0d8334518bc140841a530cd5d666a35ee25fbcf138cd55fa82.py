import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_bias_kernel(
    X,          # [B, IC, W]  already-erf'd activations
    W,          # [OC, IC, K]
    BIAS,       # [OC, 1]
    OUT,        # [B, OC, W]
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
        in_pos = w_idx - (K - 1 - k)
        w_ok = (in_pos >= 0) & (in_pos < Wd)
        for ic in range(0, IC):
            xe = tl.load(X + pid_b * IC * Wd + ic * Wd + in_pos, mask=w_ok, other=0.0)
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
        x_e = torch.erf(x).contiguous()
        B, IC, Wd = x_e.shape
        OC = self.out_channels
        K = self.kernel_size
        S = self.stride

        weight = self.conv1d.weight.contiguous()
        bias = self.bias.contiguous()

        if S == 1:
            out = torch.empty((B, OC, Wd), dtype=x_e.dtype, device=x_e.device)
            BLK_W = 32
            BLK_OC = 8
            grid = (triton.cdiv(Wd, BLK_W), B, triton.cdiv(OC, BLK_OC))
            _conv1d_bias_kernel[grid](
                x_e, weight, bias, out,
                B, IC, OC, K, Wd,
                BLK_W=BLK_W, BLK_OC=BLK_OC,
            )
            return out
        else:
            conv = self.conv1d(x_e)
            return conv + self.bias
