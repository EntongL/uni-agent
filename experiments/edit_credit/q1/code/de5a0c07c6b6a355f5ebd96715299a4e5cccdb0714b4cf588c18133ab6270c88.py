import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_avgpool_kernel(
    x_ptr, weight_ptr, bias_ptr,
    out_ptr,
    B, C, H, W,
    K, S,
    eps,
    H_out, W_out,
    N_OUT,
    BLOCK_HW: tl.constexpr,
    BK: tl.constexpr,
    NUM_PROG: tl.constexpr,
):
    pid = tl.program_id(0)
    stride = tl.num_programs(0)

    HW = H * W
    offs_hw = tl.arange(0, BLOCK_HW)
    hw_mask = offs_hw < HW

    for flat in tl.range(pid, N_OUT, stride):
        b = flat // (C * H_out * W_out)
        rem = flat % (C * H_out * W_out)
        c = rem // (H_out * W_out)
        rem2 = rem % (H_out * W_out)
        oh = rem2 // W_out
        ow = rem2 % W_out

        # ---- per-channel mean/var over (B, H, W) ----
        x_base = x_ptr + (b * C + c) * HW
        s1 = tl.zeros((BLOCK_HW,), dtype=tl.float32)
        s2 = tl.zeros((BLOCK_HW,), dtype=tl.float32)
        for base in tl.range(0, B * HW, BLOCK_HW):
            idx = base + offs_hw
            m = idx < (B * HW)
            xb = tl.load(x_base + idx, mask=m, other=0.0)
            s1 += xb
            s2 += xb * xb
        mean = tl.sum(s1) / (B * HW)
        var = tl.sum(s2) / (B * HW) - mean * mean

        # ---- normalize this (b,c) plane ----
        w = tl.load(weight_ptr + c)
        bpar = tl.load(bias_ptr + c)
        inv_std = 1.0 / tl.sqrt(var + eps)
        scale = w * inv_std
        shift = bpar - mean * scale

        # ---- avg pool over KxK window (2D tile) ----
        oh0 = oh * S
        ow0 = ow * S
        kh = tl.arange(0, BK)
        kw = tl.arange(0, BK)
        ih = oh0 + kh[:, None]
        iw = ow0 + kw[None, :]
        ok = (ih < H) & (iw < W)
        xv = tl.load(x_ptr + (b * C + c) * HW + ih * W + iw, mask=ok, other=0.0)
        nv = xv * scale + shift
        acc = tl.sum(tl.where(ok, nv, 0.0))
        cnt = tl.sum(tl.where(ok, 1.0, 0.0))
        val = acc / cnt

        tl.store(out_ptr + flat, val)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, in_channels, num_units, kernel_size, stride):
        super().__init__()
        self.in_channels = in_channels
        self.num_units = num_units
        self.kernel_size = kernel_size
        self.stride = stride
        self.weight = nn.Parameter(torch.ones(in_channels))
        self.bias = nn.Parameter(torch.zeros(in_channels))
        self.register_buffer("running_mean", torch.zeros(in_channels))
        self.register_buffer("running_var", torch.ones(in_channels))
        self.eps = 1e-5
        self.momentum = 0.1

    def forward(self, x):
        B, C, H, W = x.shape
        K = self.kernel_size
        S = self.stride
        H_out = (H - K) // S + 1
        W_out = (W - K) // S + 1
        out = torch.empty((B, C, H_out, W_out), device=x.device, dtype=x.dtype)

        HW = H * W
        n_out = B * C * H_out * W_out
        block_hw = min(_next_pow2(HW), 1024)
        bk = _next_pow2(K)
        grid = (256,)
        _bn2d_avgpool_kernel[grid](
            x, self.weight, self.bias,
            out,
            B, C, H, W,
            K, S,
            self.eps,
            H_out, W_out,
            n_out,
            BLOCK_HW=block_hw,
            BK=bk,
            NUM_PROG=256,
        )
        return out
