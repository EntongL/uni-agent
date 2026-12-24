import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_im2col_kernel(
    input_ptr, weight_ptr, bias_ptr, out_ptr,
    batch_size, in_channels, out_channels, in_h, in_w,
    out_h, out_w,
    stride, padding, kernel_size,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
):
    oc_per_block: tl.constexpr = out_channels // BLOCK_M
    pid = tl.program_id(0)
    oc_block = pid % oc_per_block
    rem = pid // oc_per_block
    ow = rem % out_w
    oh = rem // out_w

    oc_start = oc_block * BLOCK_M
    oc_idx = oc_start + tl.arange(0, BLOCK_M)
    oc_mask = oc_idx < out_channels

    # K = in_channels * kernel_size * kernel_size
    K = in_channels * kernel_size * kernel_size
    k_idx = tl.arange(0, BLOCK_K)
    k_mask = k_idx < K

    for bb in range(batch_size):
        # Build im2col patch vector of length K for this (oh, ow)
        # k index layout: ic * (kh*kw) + kh*kw + kw  ->  ic = k // (kh*kw), rem = k % (kh*kw), kh = rem // kw, kw = rem % kw
        kw_dim = kernel_size * kernel_size
        ic = k_idx // kw_dim
        remk = k_idx % kw_dim
        kh = remk // kernel_size
        kw = remk % kernel_size
        ih = oh * stride + kh - padding
        iw = ow * stride + kw - padding
        in_mask = (ih >= 0) & (ih < in_h) & (iw >= 0) & (iw < in_w) & k_mask
        # input [bb, ic, ih, iw]
        in_vec = tl.load(
            input_ptr + (bb * in_channels + ic) * in_h * in_w + ih * in_w + iw,
            mask=in_mask, other=0.0,
        )
        # weight [oc, ic, kh, kw] -> for each oc in oc_idx, k in k_idx
        # weight index = oc * K + k_idx
        w_block = tl.load(
            weight_ptr + oc_idx[:, None] * K + k_idx[None, :],
            mask=oc_mask[:, None] & k_mask[None, :], other=0.0,
        )
        acc = tl.sum(in_vec[None, :] * w_block, axis=1)
        b_val = tl.load(bias_ptr + oc_idx, mask=oc_mask, other=0.0)
        acc += b_val
        tl.store(out_ptr + (bb * out_channels + oc_idx) * out_h * out_w + oh * out_w + ow,
                 acc, mask=oc_mask)


@triton.jit
def _relu_kernel(x_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(x_ptr + offs, tl.maximum(x, 0.0), mask=mask)


@triton.jit
def _clamp_kernel(x_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(x_ptr + offs, tl.minimum(x, 0.5), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, layer_config):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.num_layers = layer_config[0]
        # Mirror reference parameter names: seq.0, seq.2, seq.4, seq.6 are Conv2d
        self.seq = nn.Sequential()
        self.seq.add_module('0', nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding))
        self.seq.add_module('1', nn.ReLU())
        for i in range(layer_config[0]):
            idx = 2 * (i + 1)
            self.seq.add_module(str(idx), nn.Conv2d(out_channels, out_channels, kernel_size, stride=1, padding=padding))
            self.seq.add_module(str(idx + 1), nn.ReLU())

    def _conv2d(self, x, weight, bias, in_channels, out_channels, in_h, in_w, out_h, out_w, stride, padding, kernel_size):
        out = torch.empty(x.shape[0], out_channels, out_h, out_w, device=x.device, dtype=torch.float32)
        BLOCK_M = 16
        K = in_channels * kernel_size * kernel_size
        BLOCK_K = 16
        while BLOCK_K < K:
            BLOCK_K *= 2
        grid = (out_h * out_w * (out_channels // BLOCK_M),)
        _conv2d_im2col_kernel[grid](
            x, weight, bias, out,
            x.shape[0], in_channels, out_channels, in_h, in_w,
            out_h, out_w,
            stride, padding, kernel_size,
            BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        return out

    def forward(self, x):
        x = x.to(torch.float32)
        k = self.kernel_size
        p = self.padding
        s = self.stride
        convs = [self.seq[0], self.seq[2], self.seq[4], self.seq[6]]
        # first conv
        in_h, in_w = x.shape[2], x.shape[3]
        out_h = (in_h + 2 * p - k) // s + 1
        out_w = (in_w + 2 * p - k) // s + 1
        x = self._conv2d(x, convs[0].weight, convs[0].bias, self.in_channels, self.out_channels, in_h, in_w, out_h, out_w, s, p, k)
        n = x.numel()
        _relu_kernel[(n // 4096 + 1,)](x, n, BLOCK=4096)
        for i in range(self.num_layers):
            conv = convs[i + 1]
            in_h, in_w = x.shape[2], x.shape[3]
            out_h = in_h + 2 * p - k + 1
            out_w = in_w + 2 * p - k + 1
            x = self._conv2d(x, conv.weight, conv.bias, self.out_channels, self.out_channels, in_h, in_w, out_h, out_w, 1, p, k)
            n = x.numel()
            _relu_kernel[(n // 4096 + 1,)](x, n, BLOCK=4096)
        n = x.numel()
        _clamp_kernel[(n // 4096 + 1,)](x, n, BLOCK=4096)
        return x
