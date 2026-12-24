import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _deconv_relu_pool_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch_size, in_channels, out_channels,
    H_in, W_in, H_out, W_out,
    stride, padding, output_padding, kernel_size,
    BLK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    n_blocks = (W_out // 2)
    o_h = pid // n_blocks
    o_w_block = pid % n_blocks
    n = 0  # batch handled via outer loop? use pid mapping
    # We'll map: pid over (batch, o_h, o_w_block)
    # Recompute properly:
    # total = batch_size * H_out * (W_out//2)
    # Use linear decomposition
    pass


@triton.jit
def _conv_transpose2d_relu_maxpool(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch_size, in_channels, out_channels,
    H_in, W_in, H_out, W_out,
    stride, padding, output_padding, kernel_size,
    BLK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    # grid: batch_size * H_out * (W_out // 2)
    w_blocks = W_out // 2
    o_w_block = pid % w_blocks
    tmp = pid // w_blocks
    o_h = tmp % H_out
    n = tmp // H_out

    # output spatial region for this program: rows [o_h*2, o_h*2+2), cols [o_w_block*2, o_w_block*2+2)
    # We compute the 2x2 output block.
    # For each output channel oc, compute the 2x2 values.

    # deconv output size H_out x W_out
    # out[n, oc, oh, ow] = sum_ic sum_kh sum_kw w[oc, ic, kh, kw] * x_padded[n, ic, oh*stride - padding + kh, ow*stride - padding + kw] + b[oc]
    # Then ReLU, then maxpool 2x2 stride 2.
    # Final output: pool_out[n, oc, o_h, o_w_block] = max of deconv_relu over 2x2 block

    # For a given output pixel (oh, ow) in the 2x2 block:
    #   oh = o_h*2 + dh, dw = o_w_block*2 + dw, dh,dw in {0,1}
    #   x index: ih = oh*stride - padding + kh, iw = ow*stride - padding + kw
    #   valid if 0 <= ih < H_in and 0 <= iw < W_in

    # We loop over oc in blocks of BLK_W? No, oc is the channel dim.
    # Let's process all out_channels at once for the 2x2 block.
    # out_channels = 16, so we can do all 16 at once.

    oc = tl.arange(0, 32)  # pad to 32 for vectorization, mask to out_channels
    oc_mask = oc < out_channels

    # For each of the 4 positions in the 2x2 block, compute the deconv output for all oc.
    # Then take max across the 4 positions after ReLU.

    # Position (0,0): oh = o_h*2, ow = o_w_block*2
    # Position (0,1): oh = o_h*2, ow = o_w_block*2+1
    # Position (1,0): oh = o_h*2+1, ow = o_w_block*2
    # Position (1,1): oh = o_h*2+1, ow = o_w_block*2+1

    result = tl.zeros((32,), dtype=tl.float32)

    for dh in tl.static_range(2):
        for dw in tl.static_range(2):
            oh = o_h * 2 + dh
            ow = o_w_block * 2 + dw

            # For this output pixel, accumulate over ic, kh, kw
            acc = tl.zeros((32,), dtype=tl.float32)
            for ic in range(in_channels):
                for kh in range(kernel_size):
                    for kw in range(kernel_size):
                        ih = oh * stride - padding + kh
                        iw = ow * stride - padding + kw
                        # bounds check on input
                        if (ih >= 0) and (ih < H_in) and (iw >= 0) and (iw < W_in):
                            # load x[n, ic, ih, iw]
                            x_val = tl.load(x_ptr + n * in_channels * H_in * W_in
                                            + ic * H_in * W_in + ih * W_in + iw)
                            # load w[oc, ic, kh, kw] for all oc
                            w_vals = tl.load(w_ptr + oc * in_channels * kernel_size * kernel_size
                                             + ic * kernel_size * kernel_size
                                             + kh * kernel_size + kw,
                                             mask=oc_mask, other=0.0)
                            acc += w_vals * x_val
            # add bias
            bias_val = tl.load(b_ptr + oc, mask=oc_mask, other=0.0)
            acc += bias_val
            # ReLU
            acc = tl.maximum(acc, 0.0)
            # max across the 2x2 block
            result = tl.maximum(result, acc)

    # store: out[n, oc, o_h, o_w_block]
    out_idx = n * out_channels * H_out * w_blocks + oc * H_out * w_blocks + o_h * w_blocks + o_w_block
    tl.store(out_ptr + out_idx, result, mask=oc_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.bias = bias
        # Create the conv to get weights
        self.deconv = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding,
            output_padding=output_padding, bias=bias,
        )

    def forward(self, x):
        x = x.contiguous()
        w = self.deconv.weight  # [out_channels, in_channels, k, k]
        b = self.deconv.bias    # [out_channels]

        batch_size, in_ch, H_in, W_in = x.shape
        k = self.kernel_size
        s = self.stride
        p = self.padding
        op = self.output_padding

        H_out = (H_in - 1) * s - 2 * p + k + op
        W_out = (W_in - 1) * s - 2 * p + k + op

        # pool output size
        H_pool = H_out // 2
        W_pool = W_out // 2

        out = torch.empty((batch_size, self.out_channels, H_pool, W_pool),
                          dtype=x.dtype, device=x.device)

        w_blocks = W_pool
        grid = (batch_size * H_pool * w_blocks,)

        _conv_transpose2d_relu_maxpool[grid](
            x, w, b, out,
            batch_size, in_ch, self.out_channels,
            H_in, W_in, H_out, W_out,
            s, p, op, k,
            BLK_W=32,
            num_warps=4,
        )
        return out
