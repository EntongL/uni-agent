import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_relu_row_kernel(
    X_ptr, W_ptr, B_ptr, Out_ptr,
    batch, in_ch, out_ch, H, W, pad,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """Conv2d + ReLU for stride=1, kernel=3, pad=1.
    Each program handles one (batch, output_row, oc_block).
    X: [batch, in_ch, H, W]
    W: [out_ch, in_ch, 3, 3]  (PyTorch layout)
    B: [out_ch]
    Out: [batch, out_ch, H, W]
    """
    pid = tl.program_id(0)
    n_per_row = out_ch // BLOCK_N
    batch_idx = pid // (H * n_per_row)
    rem = pid % (H * n_per_row)
    out_row = rem // n_per_row
    oc_block = rem % n_per_row

    oc_start = oc_block * BLOCK_N
    oc_range = oc_start + tl.arange(0, BLOCK_N)

    oh = out_row
    ow_range = tl.arange(0, BLOCK_M)
    ow_mask = ow_range < W

    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)

    for ic in range(in_ch):
        for kh in range(3):
            for kw in range(3):
                ih = oh + kh - pad
                iw = ow_range + kw - pad
                x_vals = tl.load(X_ptr + (batch_idx * in_ch + ic) * H * W + ih * W + iw, mask=ow_mask, other=0.0)
                w_vals = tl.load(W_ptr + (oc_range * in_ch + ic) * 9 + kh * 3 + kw)
                acc += w_vals[:, None] * x_vals[None, :]

    bias = tl.load(B_ptr + oc_range)
    acc += bias[:, None]
    acc = tl.maximum(acc, 0.0)

    out_ptr = Out_ptr + (batch_idx * out_ch + oc_range)[:, None] * H * W + oh * W + ow_range[None, :]
    tl.store(out_ptr, acc, mask=ow_mask[None, :])


@triton.jit
def _conv2d_final_row_kernel(
    X_ptr, W_ptr, B_ptr, Out_ptr,
    batch, in_ch, out_ch, H, W, pad,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """Conv2d + ReLU + min(x, 0.5) for the last layer."""
    pid = tl.program_id(0)
    n_per_row = out_ch // BLOCK_N
    batch_idx = pid // (H * n_per_row)
    rem = pid % (H * n_per_row)
    out_row = rem // n_per_row
    oc_block = rem % n_per_row

    oc_start = oc_block * BLOCK_N
    oc_range = oc_start + tl.arange(0, BLOCK_N)

    oh = out_row
    ow_range = tl.arange(0, BLOCK_M)
    ow_mask = ow_range < W

    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)

    for ic in range(in_ch):
        for kh in range(3):
            for kw in range(3):
                ih = oh + kh - pad
                iw = ow_range + kw - pad
                x_vals = tl.load(X_ptr + (batch_idx * in_ch + ic) * H * W + ih * W + iw, mask=ow_mask, other=0.0)
                w_vals = tl.load(W_ptr + (oc_range * in_ch + ic) * 9 + kh * 3 + kw)
                acc += w_vals[:, None] * x_vals[None, :]

    bias = tl.load(B_ptr + oc_range)
    acc += bias[:, None]
    acc = tl.maximum(acc, 0.0)
    acc = tl.minimum(acc, 0.5)

    out_ptr = Out_ptr + (batch_idx * out_ch + oc_range)[:, None] * H * W + oh * W + ow_range[None, :]
    tl.store(out_ptr, acc, mask=ow_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, layer_config):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.layer_config = layer_config
        n_extra = layer_config[0]
        self.n_layers = 1 + n_extra

        # Create conv layers matching the reference structure for weight transfer
        self.conv0 = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=True)
        self.convs = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, kernel_size, stride=1, padding=padding, bias=True)
            for _ in range(n_extra)
        ])

    def forward(self, x):
        batch, C_in, H, W = x.shape
        out_ch = self.out_channels
        pad = self.padding

        # Extract weights/biases into contiguous flat tensors
        all_w = []
        all_b = []
        for conv in [self.conv0] + list(self.convs):
            all_w.append(conv.weight.data.contiguous())
            all_b.append(conv.bias.data.contiguous())

        # Intermediate buffers
        buf = x.contiguous()
        BLOCK_M = 32
        BLOCK_N = 16

        for i in range(self.n_layers):
            out = torch.empty((batch, out_ch, H, W), dtype=torch.float32, device=x.device)
            n_per_row = out_ch // BLOCK_N
            grid = (batch * H * n_per_row,)
            if i < self.n_layers - 1:
                _conv2d_relu_row_kernel[grid](
                    buf, all_w[i], all_b[i], out,
                    batch, buf.shape[1], out_ch, H, W, pad,
                    BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
                )
            else:
                _conv2d_final_row_kernel[grid](
                    buf, all_w[i], all_b[i], out,
                    batch, buf.shape[1], out_ch, H, W, pad,
                    BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
                )
            buf = out

        return buf
