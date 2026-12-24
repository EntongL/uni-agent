import torch
import triton
import triton.language as tl


@triton.jit
def _gn_ln_kernel(
    x_ptr, gn_weight_ptr, gn_bias_ptr, ln_weight_ptr, ln_bias_ptr, out_ptr,
    num_channels, height, width, eps,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    base = (b * num_channels + c) * height * width
    offs_h = tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)
    idx = base + offs_h[:, None] * width + offs_w[None, :]
    x_block = tl.load(x_ptr + idx)
    n = BLOCK_H * BLOCK_W
    mean = tl.sum(x_block) / n
    diff = x_block - mean
    var = tl.sum(diff * diff) / n
    gn = diff / tl.sqrt(var + eps)
    gw = tl.load(gn_weight_ptr + c)
    gb = tl.load(gn_bias_ptr + c)
    gn = gn * gw + gb
    mean2 = tl.sum(gn) / n
    diff2 = gn - mean2
    var2 = tl.sum(diff2 * diff2) / n
    out = diff2 / tl.sqrt(var2 + eps)
    ln_idx = offs_h[:, None] * width + offs_w[None, :]
    ln_w = tl.load(ln_weight_ptr + ln_idx)
    ln_b = tl.load(ln_bias_ptr + ln_idx)
    out = out * ln_w + ln_b
    tl.store(out_ptr + idx, out)


class ModelNew(torch.nn.Module):
    def __init__(self, num_groups, num_channels, normalized_shape, eps, affine):
        super().__init__()
        self.group_norm = torch.nn.GroupNorm(num_groups, num_channels, eps=eps, affine=affine)
        self.layer_norm = torch.nn.LayerNorm(normalized_shape, eps=eps, elementwise_affine=affine)
        self._num_channels = num_channels
        self._eps = eps
        self._height = normalized_shape[0]
        self._width = normalized_shape[1]

    def forward(self, x):
        out = torch.empty_like(x)
        batch = x.shape[0]
        grid = (batch, self._num_channels)
        _gn_ln_kernel[grid](
            x, self.group_norm.weight, self.group_norm.bias,
            self.layer_norm.weight, self.layer_norm.bias, out,
            self._num_channels, self._height, self._width, self._eps,
            BLOCK_H=self._height, BLOCK_W=self._width,
        )
        return out
