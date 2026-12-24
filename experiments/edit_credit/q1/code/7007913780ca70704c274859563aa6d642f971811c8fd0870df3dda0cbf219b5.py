import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_avgpool_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    running_mean_ptr,
    running_var_ptr,
    out_ptr,
    B, C, H, W,
    K, S,
    OH, OW,
    eps,
    momentum,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    ohv = tl.arange(0, BLOCK_H)
    owv = tl.arange(0, BLOCK_W)
    ohv = tl.where(ohv < H, ohv, 0)
    owv = tl.where(owv < W, owv, 0)

    for idx in range(pid, B * C * OH * OW, nprog):
        b = idx // (C * OH * OW)
        rem = idx % (C * OH * OW)
        c = rem // (OH * OW)
        rem2 = rem % (OH * OW)
        oh = rem2 // OW
        ow = rem2 % OW

        # BatchNorm2d statistics (batch + spatial)
        mean = tl.load(running_mean_ptr + c)
        var = tl.load(running_var_ptr + c)
        w = tl.load(weight_ptr + c)
        bpar = tl.load(bias_ptr + c)
        inv_std = 1.0 / tl.sqrt(var + eps)

        # BatchNorm2d: y = (x - mean) * inv_std * weight + bias
        y = tl.zeros((BLOCK_H, BLOCK_W), dtype=x_ptr.dtype.element_ty)
        for kh in tl.range(K):
            for kw in tl.range(K):
                ih = ohv + kh
                iw = owv + kw
                ih = tl.where(ih < H, ih, 0)
                iw = tl.where(iw < W, iw, 0)
                ptr = x_ptr + ((b * C + c) * H + ih) * W + iw
                xv = tl.load(ptr)
                yv = (xv - mean) * inv_std * w + bpar
                y += yv

        # AvgPool2d: average over the K x K window
        y = y / (K * K)

        # Store output tile
        optr = out_ptr + ((b * C + c) * OH + oh) * OW + ow
        optr = optr + tl.arange(0, BLOCK_H)[:, None] * OW + tl.arange(0, BLOCK_W)[None, :]
        tl.store(optr, y)


class ModelNew(nn.Module):
    def __init__(self, in_channels, num_units, kernel_size, stride):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(in_channels)
        self.avg_pool = nn.AvgPool2d(kernel_size=kernel_size, stride=stride)
        self.num_units = num_units
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, x):
        B, C, H, W = x.shape
        K = self.kernel_size
        S = self.stride
        OH = (H - K) // S + 1
        OW = (W - K) // S + 1

        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        bn = self.batch_norm
        eps = bn.eps
        momentum = bn.momentum
        weight = bn.weight
        bias = bn.bias
        running_mean = bn.running_mean
        running_var = bn.running_var

        BLOCK_H = max(1, triton.next_power_of_2(H))
        BLOCK_W = max(1, triton.next_power_of_2(W))

        grid = (256,)
        _bn_avgpool_kernel[grid](
            x, weight, bias, running_mean, running_var, out,
            B, C, H, W, K, S, OH, OW,
            eps, momentum,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
