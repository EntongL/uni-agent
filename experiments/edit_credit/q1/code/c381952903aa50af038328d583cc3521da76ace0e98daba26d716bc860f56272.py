import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_t2d_relu_maxpool_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    N, H, W,
    Cin: tl.constexpr, Cout: tl.constexpr,
    KH: tl.constexpr, KW: tl.constexpr,
    Stride: tl.constexpr, Padding: tl.constexpr,
    OH, OW,
    BLOCK_OW: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    total_items = N * Cout * OH
    items_per_prog = tl.cdiv(total_items, NUM_PROGS)
    start_item = tl.program_id(0) * items_per_prog
    end_item = tl.minimum(start_item + items_per_prog, total_items)

    for item in range(start_item, end_item):
        oh = item % OH
        tmp = item // OH
        co = tmp % Cout
        n = tmp // Cout

        for ow_start in range(0, OW, BLOCK_OW):
            ow_offsets = ow_start + tl.arange(0, BLOCK_OW)
            ow_mask = ow_offsets < OW

            result = tl.zeros((BLOCK_OW,), dtype=tl.float32)

            for di in tl.static_range(2):
                for dj in tl.static_range(2):
                    y = 2 * oh + di
                    x = 2 * ow_offsets + dj

                    val = tl.zeros((BLOCK_OW,), dtype=tl.float32)
                    for ky in tl.static_range(KH):
                        for kx in tl.static_range(KW):
                            # For ConvTranspose2d: input_pos = (output_pos - padding - kernel_pos) / stride
                            # But the correct mapping: output_pos = input_pos * stride - padding + kernel_pos
                            # So: input_pos = (output_pos + padding - kernel_pos) / stride
                            # Wait, let me think again.
                            # ConvTranspose2d: out[n, co, y, x] = sum over ci, ky, kx of
                            #   in[n, ci, (y - padding - ky) / stride, (x - padding - kx) / stride] * weight[ci, co, ky, kx]
                            # where (y - padding - ky) must be divisible by stride and in bounds
                            iy_num = y - Padding - ky
                            ix_num = x - Padding - kx
                            # Check divisibility by stride
                            div_ok = (iy_num % Stride == 0) & (ix_num % Stride == 0)
                            iy = iy_num // Stride
                            ix = ix_num // Stride
                            valid = div_ok & (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W) & ow_mask
                            for ci in tl.static_range(Cin):
                                w_val = tl.load(weight_ptr + co * Cin * KH * KW + ci * KH * KW + ky * KW + kx)
                                x_val = tl.load(x_ptr + n * Cin * H * W + ci * H * W + iy * W + ix, mask=valid, other=0.0)
                                val += x_val * w_val
                    b_val = tl.load(bias_ptr + co)
                    val += b_val
                    val = tl.maximum(val, 0.0)
                    result = tl.maximum(result, val)

            tl.store(out_ptr + n * Cout * OH * OW + co * OH * OW + oh * OW + ow_offsets, result, mask=ow_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.deconv = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            bias=bias,
        )
        self.sequential = nn.Sequential(nn.ReLU(), nn.MaxPool2d(kernel_size=2, stride=2))

    def forward(self, x):
        N, Cin, H, W = x.shape
        Cout = self.deconv.out_channels
        KH = KW = self.deconv.kernel_size[0]
        Stride = self.deconv.stride[0]
        Padding = self.deconv.padding[0]
        OutputPadding = self.deconv.output_padding[0]

        # Correct ConvTranspose2d output size formula:
        # output_size = (input_size - 1) * stride - 2 * padding + kernel_size + output_padding
        OH_full = (H - 1) * Stride - 2 * Padding + KH + OutputPadding
        OW_full = (W - 1) * Stride - 2 * Padding + KW + OutputPadding
        OH = OH_full // 2
        OW = OW_full // 2

        weight = self.deconv.weight
        bias = self.deconv.bias

        weight_t = weight.permute(1, 0, 2, 3).contiguous()

        out = torch.empty((N, Cout, OH, OW), device=x.device, dtype=x.dtype)

        NUM_PROGS = 256
        BLOCK_OW = 32
        grid = (NUM_PROGS,)
        _conv_t2d_relu_maxpool_kernel[grid](
            x, weight_t, bias, out,
            N, H, W,
            Cin=Cin, Cout=Cout,
            KH=KH, KW=KW,
            Stride=Stride, Padding=Padding,
            OH=OH, OW=OW,
            BLOCK_OW=BLOCK_OW,
            NUM_PROGS=NUM_PROGS,
        )

        return out
