import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_avgpool_kernel(
    x_ptr, weight_ptr, bias_ptr,
    running_mean_ptr, running_var_ptr,
    out_ptr,
    B, C, H, W,
    K, S,
    eps,
    momentum,
    H_out, W_out,
):
    pid = tl.program_id(0)
    b = pid // (C * H_out * W_out)
    rem = pid % (C * H_out * W_out)
    c = rem // (H_out * W_out)
    rem2 = rem % (H_out * W_out)
    oh = rem2 // W_out
    ow = rem2 % W_out

    # ---- per-channel mean/var over (B, H, W) ----
    HW = H * W
    offs_hw = tl.arange(0, HW)
    x_base = x_ptr + (b * C + c) * HW
    s1 = tl.zeros((HW,), dtype=tl.float32)
    s2 = tl.zeros((HW,), dtype=tl.float32)
    for base in tl.range(0, B * HW, HW):
        xb = tl.load(x_base + base + offs_hw)
        s1 += xb
        s2 += xb * xb
    mean = s1 / (B * HW)
    var = s2 / (B * HW) - mean * mean

    # ---- update running stats (in-place, matches torch) ----
    rm = tl.load(running_mean_ptr + c)
    rv = tl.load(running_var_ptr + c)
    new_rm = (1.0 - momentum) * rm + momentum * mean
    new_rv = (1.0 - momentum) * rv + momentum * (B * HW / (B * HW - 1.0)) * var
    tl.store(running_mean_ptr + c, new_rm)
    tl.store(running_var_ptr + c, new_rv)

    # ---- normalize this (b,c) plane ----
    w = tl.load(weight_ptr + c)
    bpar = tl.load(bias_ptr + c)
    inv_std = 1.0 / tl.sqrt(var + eps)
    scale = w * inv_std
    shift = bpar - mean * scale

    # ---- avg pool over KxK window ----
    oh0 = oh * S
    ow0 = ow * S
    acc = tl.zeros((1,), dtype=tl.float32)
    cnt = tl.zeros((1,), dtype=tl.float32)
    for kh_i in tl.range(0, K):
        for kw_i in tl.range(0, K):
            ih = oh0 + kh_i
            iw = ow0 + kw_i
            ok = (ih < H) & (iw < W)
            xv = tl.load(x_ptr + (b * C + c) * HW + ih * W + iw, mask=ok, other=0.0)
            nv = xv * scale + shift
            acc += tl.where(ok, nv, 0.0)
            cnt += tl.where(ok, 1.0, 0.0)
    val = acc / cnt

    out_idx = ((b * C + c) * H_out + oh) * W_out + ow
    tl.store(out_ptr + out_idx, val)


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

        grid = (B * C * H_out * W_out,)
        _bn2d_avgpool_kernel[grid](
            x, self.weight, self.bias,
            self.running_mean, self.running_var,
            out,
            B, C, H, W,
            K, S,
            self.eps,
            self.momentum,
            H_out, W_out,
        )
        return out
