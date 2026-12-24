import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_relu_kernel(x_ptr, w_ptr, bias_ptr, out_ptr,
                         N, H_in, W_in, H_out, W_out,
                         K: tl.constexpr, pad: tl.constexpr,
                         C_in: tl.constexpr, C_out: tl.constexpr,
                         BLOCK_CI: tl.constexpr):
    pid = tl.program_id(0)
    n = pid
    co = tl.arange(0, C_out)
    for h in tl.range(0, H_out):
        for w in tl.range(0, W_out):
            acc = tl.zeros((C_out,), dtype=tl.float32)
            for kh in tl.range(0, K):
                for kw in tl.range(0, K):
                    ih = h + kh - pad
                    iw = w + kw - pad
                    if (ih >= 0) & (ih < H_in) & (iw >= 0) & (iw < W_in):
                        for ci_start in tl.range(0, C_in, BLOCK_CI):
                            ci = ci_start + tl.arange(0, BLOCK_CI)
                            ci_mask = ci < C_in
                            x_val = tl.load(x_ptr + n * C_in * H_in * W_in
                                            + ci * H_in * W_in
                                            + ih * W_in + iw,
                                           mask=ci_mask, other=0.0)
                            w_val = tl.load(w_ptr + co[:, None] * C_in * K * K
                                            + ci[None, :] * K * K
                                            + kh * K + kw,
                                           mask=ci_mask[None, :], other=0.0)
                            acc += tl.sum(x_val[None, :] * w_val, axis=1)
            b_val = tl.load(bias_ptr + co)
            y = acc + b_val
            y = tl.maximum(y, 0.0)
            tl.store(out_ptr + n * C_out * H_out * W_out
                     + co * H_out * W_out + h * W_out + w, y)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, layer_config):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.layer_config = layer_config
        num_layers = layer_config[0]
        # Build nn.Conv2d layers exactly like the reference so param init matches.
        self._ref_conv0 = nn.Conv2d(in_channels, out_channels, kernel_size,
                                    stride=stride, padding=padding)
        self._ref_convs = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, kernel_size, stride=1, padding=padding)
            for _ in range(num_layers)
        ])

    def _conv2d(self, x, weight, bias):
        N, C_in, H_in, W_in = x.shape
        C_out = weight.shape[0]
        K = self.kernel_size
        pad = self.padding
        H_out = H_in
        W_out = W_in
        out = torch.empty((N, C_out, H_out, W_out), device=x.device, dtype=torch.float32)
        grid = (N,)
        _conv2d_relu_kernel[grid](
            x, weight, bias, out,
            N, H_in, W_in, H_out, W_out,
            K=K, pad=pad, C_in=C_in, C_out=C_out,
            BLOCK_CI=16,
            num_warps=4,
        )
        return out

    def forward(self, x):
        x = self._conv2d(x, self._ref_conv0.weight, self._ref_conv0.bias)
        for i in range(self.layer_config[0]):
            conv = self._ref_convs[i]
            x = self._conv2d(x, conv.weight, conv.bias)
        return torch.minimum(x, torch.tensor(0.5, device=x.device))
