import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_transpose2d_relu_maxpool(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch_size, in_channels, out_channels,
    H_in, W_in, H_out, W_out,
    stride, padding, output_padding, kernel_size,
    OC_BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    H_pool = H_out // 2
    W_pool = W_out // 2
    o_w_block = pid % W_pool
    o_h = pid // W_pool

    oc = tl.arange(0, OC_BLK)
    oc_mask = oc < out_channels

    for n in range(batch_size):
        result = tl.zeros((OC_BLK,), dtype=tl.float32)

        for dh in tl.static_range(2):
            for dw in tl.static_range(2):
                oh = o_h * 2 + dh
                ow = o_w_block * 2 + dw

                acc = tl.zeros((OC_BLK,), dtype=tl.float32)
                for ic in range(in_channels):
                    for kh in range(kernel_size):
                        for kw in range(kernel_size):
                            # ConvTranspose2d: out[oh] = sum w[oc,ic,kh,kw] * x[ih,iw]
                            # where ih = (oh - kh + padding) / stride (must be non-negative integer)
                            nh = oh - kh + padding
                            nw = ow - kw + padding
                            ih = nh // stride
                            iw = nw // stride
                            valid_h = (nh == ih * stride) & (nh >= 0) & (ih < H_in)
                            valid_w = (nw == iw * stride) & (nw >= 0) & (iw < W_in)
                            valid = valid_h & valid_w
                            x_idx = n * in_channels * H_in * W_in + ic * H_in * W_in + ih * W_in + iw
                            x_val = tl.load(x_ptr + x_idx, mask=valid, other=0.0)
                            w_idx = oc * in_channels * kernel_size * kernel_size + ic * kernel_size * kernel_size + kh * kernel_size + kw
                            w_vals = tl.load(w_ptr + w_idx, mask=oc_mask, other=0.0)
                            acc += w_vals * x_val
                bias_val = tl.load(b_ptr + oc, mask=oc_mask, other=0.0)
                acc += bias_val
                acc = tl.maximum(acc, 0.0)
                result = tl.maximum(result, acc)

        out_idx = n * out_channels * H_pool * W_pool + oc * H_pool * W_pool + o_h * W_pool + o_w_block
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
        self.deconv = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding,
            output_padding=output_padding, bias=bias,
        )

    def forward(self, x):
        x = x.contiguous()
        w = self.deconv.weight
        b = self.deconv.bias

        batch_size, in_ch, H_in, W_in = x.shape
        k = self.kernel_size
        s = self.stride
        p = self.padding
        op = self.output_padding

        H_out = (H_in - 1) * s - 2 * p + k + op
        W_out = (W_in - 1) * s - 2 * p + k + op

        H_pool = H_out // 2
        W_pool = W_out // 2

        out = torch.empty((batch_size, self.out_channels, H_pool, W_pool),
                          dtype=x.dtype, device=x.device)

        grid = (H_pool * W_pool,)

        _conv_transpose2d_relu_maxpool[grid](
            x, w, b, out,
            batch_size, in_ch, self.out_channels,
            H_in, W_in, H_out, W_out,
            s, p, op, k,
            OC_BLK=32,
            num_warps=4,
        )
        return out
