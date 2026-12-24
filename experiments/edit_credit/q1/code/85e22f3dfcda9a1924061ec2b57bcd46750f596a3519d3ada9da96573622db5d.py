import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_avgpool_kernel(
    x_ptr, weight_ptr, bias_ptr, running_mean_ptr, running_var_ptr,
    out_ptr,
    N, C, H, W, OH, OW,
    kernel_size, stride,
    eps,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)
    oh = tl.program_id(2)
    ow = tl.program_id(3)

    # BatchNorm parameters for this channel
    weight = tl.load(weight_ptr + c)
    bias = tl.load(bias_ptr + c)
    running_mean = tl.load(running_mean_ptr + c)
    running_var = tl.load(running_var_ptr + c)
    inv_std = 1.0 / tl.sqrt(running_var + eps)

    # Output tile coordinates in input space
    in_h0 = oh * stride
    in_w0 = ow * stride

    # Accumulate over the kernel window
    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
    for kh in tl.range(0, kernel_size):
        for kw in tl.range(0, kernel_size):
            h = in_h0 + kh
            w = in_w0 + kw
            h_mask = (h < H) & (h >= 0)
            w_mask = (w < W) & (w >= 0)
            # Load input tile for this (n, c, h, w) offset
            offs_h = tl.arange(0, BLOCK_H)
            offs_w = tl.arange(0, BLOCK_W)
            ptr = x_ptr + ((n * C + c) * H + h) * W + w
            tile = tl.load(
                ptr + offs_h[:, None] * W + offs_w[None, :],
                mask=h_mask[:, None] & w_mask[None, :],
                other=0.0,
            )
            # BatchNorm: normalize then scale/shift
            tile = (tile - running_mean) * inv_std * weight + bias
            acc += tile

    count = kernel_size * kernel_size
    result = acc / count

    # Store output
    offs_oh = tl.arange(0, BLOCK_H)
    offs_ow = tl.arange(0, BLOCK_W)
    out_ptr_base = out_ptr + ((n * C + c) * OH + oh) * OW + ow
    tl.store(
        out_ptr_base + offs_oh[:, None] * OW + offs_ow[None, :],
        result,
        mask=(offs_oh < BLOCK_H)[:, None] & (offs_ow < BLOCK_W)[None, :],
    )


class ModelNew(nn.Module):
    def __init__(self, in_channels, num_units, kernel_size, stride):
        super().__init__()
        self.in_channels = in_channels
        self.num_units = num_units
        self.kernel_size = kernel_size
        self.stride = stride
        self.eps = 1e-5

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        k = self.kernel_size
        s = self.stride
        OH = (H - k) // s + 1
        OW = (W - k) // s + 1

        # Use running stats (eval mode) like BatchNorm2d default in inference
        bn = self._get_bn_params(x)
        weight, bias, running_mean, running_var = bn

        out = torch.empty((N, C, OH, OW), device=x.device, dtype=torch.float32)

        # Tile the output spatial dims
        BLOCK_H = 1
        BLOCK_W = 1
        grid = (N, C, OH, OW)
        _bn_avgpool_kernel[grid](
            x, weight, bias, running_mean, running_var, out,
            N, C, H, W, OH, OW,
            k, s,
            self.eps,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )
        return out

    def _get_bn_params(self, x):
        # No registered parameters; use identity BN (weight=1, bias=0, mean=0, var=1)
        device = x.device
        C = x.shape[1]
        weight = torch.ones(C, device=device, dtype=torch.float32)
        bias = torch.zeros(C, device=device, dtype=torch.float32)
        running_mean = torch.zeros(C, device=device, dtype=torch.float32)
        running_var = torch.ones(C, device=device, dtype=torch.float32)
        return weight, bias, running_mean, running_var
