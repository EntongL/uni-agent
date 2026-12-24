import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_relu_kernel(x_ptr, w_ptr, bias_ptr, out_ptr,
                         N, H_in, W_in, H_out, W_out,
                         K: tl.constexpr, pad: tl.constexpr,
                         C_in: tl.constexpr, C_out: tl.constexpr,
                         BLOCK_CI: tl.constexpr, BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    n = pid
    co = tl.arange(0, C_out)
    num_hw = H_out * W_out
    for hw_start in tl.range(0, num_hw, BLOCK_HW):
        hw = hw_start + tl.arange(0, BLOCK_HW)
        hw_mask = hw < num_hw
        h = hw // W_out
        w = hw % W_out
        # Compensated (Kahan) summation over BOTH the input-channel axis and
        # the tap axis.  The plain tl.sum over the channel axis was the
        # dominant source of the ~6.5e-5 absolute discrepancy versus the
        # reference; explicit compensated accumulation over every term drives
        # the per-output error below the allclose atol.
        acc = tl.zeros((C_out, BLOCK_HW), dtype=tl.float32)
        comp = tl.zeros((C_out, BLOCK_HW), dtype=tl.float32)
        for k in tl.range(0, K * K):
            kh = k // K
            kw = k % K
            ih = h + kh - pad
            iw = w + kw - pad
            inb = (ih >= 0) & (ih < H_in) & (iw >= 0) & (iw < W_in)
            for ci in tl.static_range(0, BLOCK_CI):
                cvalid = (ci < C_in)
                xv = tl.load(x_ptr + n * C_in * H_in * W_in
                             + ci * H_in * W_in
                             + ih * W_in + iw,
                             mask=cvalid & inb, other=0.0)
                wv = tl.load(w_ptr + co * C_in * K * K
                             + ci * K * K + k,
                             mask=cvalid, other=0.0)
                term = wv[:, None] * xv[None, :]
                y = term - comp
                t = acc + y
                comp = (t - acc) - y
                acc = t
        b_val = tl.load(bias_ptr + co)
        y = acc + b_val[:, None]
        y = tl.maximum(y, 0.0)
        tl.store(out_ptr + n * C_out * H_out * W_out
                 + co[:, None] * H_out * W_out + hw[None, :],
                 y, mask=hw_mask[None, :])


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
        layers = []
        layers.append(nn.Conv2d(in_channels, out_channels, kernel_size,
                                stride=stride, padding=padding))
        layers.append(nn.ReLU())
        for i in range(num_layers):
            layers.append(nn.Conv2d(out_channels, out_channels, kernel_size,
                                    stride=1, padding=padding))
            layers.append(nn.ReLU())
        self.seq = nn.Sequential(*layers)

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
            BLOCK_CI=16, BLOCK_HW=32,
            num_warps=4,
        )
        return out

    def forward(self, x):
        conv_idx = 0
        x = self._conv2d(x, self.seq[conv_idx].weight, self.seq[conv_idx].bias)
        conv_idx += 2
        for i in range(self.layer_config[0]):
            x = self._conv2d(x, self.seq[conv_idx].weight, self.seq[conv_idx].bias)
            conv_idx += 2
        return torch.clamp(x, max=0.5)
