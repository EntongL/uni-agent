import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_relu_kernel(x_ptr, w_ptr, bias_ptr, out_ptr,
                         N, C_in, H_in, W_in, C_out, H_out, W_out,
                         K, pad,
                         BLOCK_N: tl.constexpr, BLOCK_C: tl.constexpr):
    # Each program handles one (n, co_block) tile, computing all spatial outs.
    pid = tl.program_id(0)
    co_block = pid // BLOCK_N
    n = pid % BLOCK_N  # actually n index; we use BLOCK_N programs per co? Let's do per n.
    # Simpler: pid over N * C_out_blocks
    co_start = (pid % (C_out // BLOCK_C)) * BLOCK_C
    n = pid // (C_out // BLOCK_C)

    co = co_start + tl.arange(0, BLOCK_C)
    co_mask = co < C_out

    # output spatial
    for h in range(H_out):
        for w in range(W_out):
            # gather input patch
            # im2col: for each kh, kw, ci
            acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
            for kh in tl.range(0, K):
                for kw in tl.range(0, K):
                    ih = h + kh - pad
                    iw = w + kw - pad
                    # valid?
                    if (ih >= 0) & (ih < H_in) & (iw >= 0) & (iw < W_in):
                        ci = tl.arange(0, C_in)
                        # x[n, ci, ih, iw]
                        x_val = tl.load(x_ptr + n * C_in * H_in * W_in
                                        + ci * H_in * W_in
                                        + ih * W_in + iw)
                        # w[co, ci, kh, kw]
                        w_val = tl.load(w_ptr + (co * C_in + ci) * K * K
                                        + kh * K + kw,
                                       mask=co_mask[None, :], other=0.0)
                        acc += tl.sum(x_val[:, None] * w_val, axis=0)
            # bias
            b_val = tl.load(bias_ptr + co, mask=co_mask, other=0.0)
            y = acc + b_val
            # relu
            y = tl.maximum(y, 0.0)
            tl.store(out_ptr + n * C_out * H_out * W_out
                     + co * H_out * W_out + h * W_out + w,
                     y, mask=co_mask)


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
        # first conv: in_channels -> out_channels
        self.conv0_weight = torch.randn(out_channels, in_channels, kernel_size, kernel_size) * 0.1
        self.conv0_bias = torch.zeros(out_channels)
        self.conv_weights = torch.randn(num_layers, out_channels, out_channels, kernel_size, kernel_size) * 0.1
        self.conv_biases = torch.zeros(num_layers, out_channels)

    def _conv2d(self, x, weight, bias):
        N, C_in, H_in, W_in = x.shape
        C_out = weight.shape[0]
        K = self.kernel_size
        pad = self.padding
        H_out = (H_in + 2 * pad - K) // 1 + 1
        W_out = (W_in + 2 * pad - K) // 1 + 1
        out = torch.empty((N, C_out, H_out, W_out), device=x.device, dtype=torch.float32)
        BLOCK_C = 16
        grid = (N * (C_out // BLOCK_C),)
        _conv2d_relu_kernel[grid](
            x, weight, bias, out,
            N, C_in, H_in, W_in, C_out, H_out, W_out,
            K, pad,
            BLOCK_N=1, BLOCK_C=BLOCK_C,
            num_warps=4,
        )
        return out

    def forward(self, x):
        x = self._conv2d(x, self.conv0_weight, self.conv0_bias)
        for i in range(self.layer_config[0]):
            x = self._conv2d(x, self.conv_weights[i], self.conv_biases[i])
        # torch.minimum(x, 0.5)
        return torch.minimum(x, torch.tensor(0.5, device=x.device))
