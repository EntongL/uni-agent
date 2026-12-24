import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv2d_softplus_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, C, H, W, OH, OW, L,
    K, R, S, stride, padding, dilation,
    BLOCK: tl.constexpr,
    R_C: tl.constexpr,
    S_C: tl.constexpr,
    C_C: tl.constexpr,
    K_C: tl.constexpr,
):
    num = tl.num_programs(0)
    total = N * L
    pid = tl.program_id(0)
    step = tl.cdiv(total, num)
    start = pid * step
    end = tl.minimum(start + step, total)

    for i in range(start, end):
        n = i // L
        l = i % L
        oh = l // OW
        ow = l % OW

        # gather input patch (C*R*S,) in float32
        cols = tl.arange(0, C_C * R_C * S_C)
        c = cols // (R_C * S_C)
        rs = cols % (R_C * S_C)
        r = rs // S_C
        s = rs % S_C
        in_h = oh * stride - padding + r * dilation
        in_w = ow * stride - padding + s * dilation
        mask = (in_h >= 0) & (in_h < H) & (in_w >= 0) & (in_w < W)
        x_off = ((n * C_C + c) * H + in_h) * W + in_w
        patch = tl.load(x_ptr + x_off, mask=mask, other=0.0).to(tl.float32)

        # weight: (C*R*S, K)
        kc = tl.arange(0, K_C)
        w_off = kc[None, :] * (C_C * R_C * S_C) + cols[:, None]
        w = tl.load(w_ptr + w_off).to(tl.float32)

        acc = tl.sum(patch[:, None] * w, axis=0)  # (K,)
        b = tl.load(b_ptr + kc).to(tl.float32)
        acc = acc + b
        res = tl.maximum(acc, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(acc)))

        out_off = ((n * K_C + kc) * OH + oh) * OW + ow
        tl.store(out_ptr + out_off, res.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.conv2d = nn.Conv2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation,
        )

    def forward(self, x):
        conv = self.conv2d
        weight = conv.weight
        bias = conv.bias
        K = self.out_channels
        R = self.kernel_size
        S = self.kernel_size
        stride = self.stride
        padding = self.padding
        dilation = self.dilation

        N, C, H, W = x.shape
        OH = (H + 2 * padding - dilation * (R - 1) - 1) // stride + 1
        OW = (W + 2 * padding - dilation * (S - 1) - 1) // stride + 1
        L = OH * OW

        out = torch.empty(N, K, OH, OW, device=x.device, dtype=x.dtype)
        _conv2d_softplus_kernel[(256,)](
            x, weight, bias, out,
            N, C, H, W, OH, OW, L,
            K, R, S, stride, padding, dilation,
            BLOCK=32,
            R_C=R, S_C=S, C_C=C, K_C=K,
            num_warps=4,
        )
        return out
