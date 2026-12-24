import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_kernel(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.log(x)
    tl.store(y_ptr + offs, y, mask=mask)


@triton.jit
def _conv2d_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    batch, in_ch, out_ch, height, width,
    k_h, k_w, pad_h, pad_w,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    tile_h = tl.program_id(1)
    tile_w = tl.program_id(2)

    # Output tile position
    out_h0 = tile_h * BLOCK_H
    out_w0 = tile_w * BLOCK_W

    for oc in range(out_ch):
        for n in range(batch):
            # Compute input spatial offsets for this output tile
            in_h0 = out_h0 * 1 + 0 - pad_h
            in_w0 = out_w0 * 1 + 0 - pad_w

            # Output tile element indices
            oh = out_h0 + tl.arange(0, BLOCK_H)
            ow = out_w0 + tl.arange(0, BLOCK_W)
            oh_mask = oh < height
            ow_mask = ow < width

            # Initialize accumulator
            acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)

            for ic in range(in_ch):
                for kh in range(k_h):
                    for kw in range(k_w):
                        # Input spatial position
                        ih = in_h0 + kh + tl.arange(0, BLOCK_H)
                        iw = in_w0 + kw + tl.arange(0, BLOCK_W)

                        # Load input tile: [BLOCK_H, BLOCK_W]
                        x_tile = tl.load(
                            x_ptr + (n * in_ch + ic) * height * width
                            + ih[:, None] * width + iw[None, :],
                            mask=(ih < height)[:, None] & (iw < width)[None, :] & oh_mask[:, None] & ow_mask[None, :],
                            other=0.0,
                        )
                        # Load weight: scalar for (ic, oc, kh, kw)
                        w_val = tl.load(
                            w_ptr + oc * in_ch * k_h * k_w
                            + ic * k_h * k_w + kh * k_w + kw
                        )
                        acc += x_tile * w_val

            # Add bias
            bias_val = tl.load(bias_ptr + oc)
            acc += bias_val

            # Store output tile
            tl.store(
                out_ptr + (n * out_ch + oc) * height * width
                + oh[:, None] * width + ow[None, :],
                acc,
                mask=oh_mask[:, None] & ow_mask[None, :],
            )


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.bias = bias

        # Initialize weights similar to nn.Conv2d
        k_h, k_w = kernel_size
        weight = torch.empty(out_channels, in_channels, k_h, k_w, dtype=torch.float32)
        # Kaiming uniform init (same as PyTorch default for Conv2d)
        import math
        fan_in = in_channels * k_h * k_w
        bound = 1.0 / math.sqrt(fan_in)
        weight.uniform_(-bound, bound)
        self.register_parameter('weight', nn.Parameter(weight))

        if bias:
            bias_param = torch.empty(out_channels, dtype=torch.float32)
            bias_param.uniform_(-bound, bound)
            self.register_parameter('bias', nn.Parameter(bias_param))
        else:
            self.register_parameter('bias', None)

    def forward(self, x):
        batch, in_ch, height, width = x.shape
        out_ch = self.out_channels
        k_h, k_w = self.kernel_size
        pad_h, pad_w = self.padding

        # Step 1: log
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_LOG = 1024
        grid_log = (triton.cdiv(n_elements, BLOCK_LOG),)
        _log_kernel[grid_log](x, y, n_elements, BLOCK=BLOCK_LOG)

        # Step 2: conv2d
        out = torch.empty(batch, out_ch, height, width, dtype=torch.float32)

        BLOCK_H = 16
        BLOCK_W = 16
        grid = (out_ch * batch, triton.cdiv(height, BLOCK_H), triton.cdiv(width, BLOCK_W))

        if self.bias is not None:
            _conv2d_kernel[grid](
                y, self.weight, self.bias, out,
                batch, in_ch, out_ch, height, width,
                k_h, k_w, pad_h, pad_w,
                BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
            )
        else:
            # Use a dummy bias of zeros
            zero_bias = torch.zeros(1, dtype=torch.float32, device=x.device)
            _conv2d_kernel[grid](
                y, self.weight, zero_bias, out,
                batch, in_ch, out_ch, height, width,
                k_h, k_w, pad_h, pad_w,
                BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
            )

        return out
