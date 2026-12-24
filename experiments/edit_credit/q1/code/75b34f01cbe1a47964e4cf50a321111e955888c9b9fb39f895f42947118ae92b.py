import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_relu_kernel(
    input_ptr, weight_ptr, bias_ptr, output_ptr,
    in_h, in_w, out_h, out_w,
    IC: tl.constexpr, OC: tl.constexpr,
    pad: tl.constexpr,
):
    pid = tl.program_id(0)
    oc = pid % OC
    b = pid // OC

    oh = tl.arange(0, 32)
    ow = tl.arange(0, 32)
    oh2d = oh[:, None]
    ow2d = ow[None, :]
    out_mask = (oh2d < out_h) & (ow2d < out_w)

    result = tl.zeros((32, 32), dtype=tl.float64)

    for ic in tl.static_range(IC):
        for kh in tl.static_range(3):
            for kw in tl.static_range(3):
                w_val = tl.load(weight_ptr + (oc * IC + ic) * 9 + kh * 3 + kw).to(tl.float64)
                ih = oh2d + kh - pad
                iw = ow2d + kw - pad
                valid = (ih >= 0) & (ih < in_h) & (iw >= 0) & (iw < in_w)
                inp = tl.load(
                    input_ptr + (b * IC + ic) * in_h * in_w + ih * in_w + iw,
                    mask=valid, other=0.0,
                ).to(tl.float64)
                result += w_val * inp

    b_val = tl.load(bias_ptr + oc).to(tl.float64)
    result = tl.maximum(result + b_val, 0.0)

    tl.store(
        output_ptr + (b * OC + oc) * out_h * out_w + oh2d * out_w + ow2d,
        result.to(tl.float32),
        mask=out_mask,
    )


@triton.jit
def _min_kernel(x_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    vals = tl.load(x_ptr + offs, mask=mask)
    tl.store(x_ptr + offs, tl.minimum(vals, 0.5), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, layer_config):
        super().__init__()
        self.padding = padding
        self.kernel_size = kernel_size
        self.stride = stride
        self.n_layers = layer_config[0]
        self.conv0 = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.convs = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, kernel_size, stride=1, padding=padding)
            for _ in range(layer_config[0])
        ])

    def forward(self, x):
        x = x.contiguous()
        B, C_in, H, W = x.shape
        oc = self.conv0.out_channels
        n = self.n_layers
        h_out = (H + 2 * self.padding - self.kernel_size) // self.stride + 1
        w_out = (W + 2 * self.padding - self.kernel_size) // self.stride + 1

        out = torch.empty(B, oc, h_out, w_out, device=x.device, dtype=torch.float32)
        _conv2d_relu_kernel[(B * oc,)](
            x, self.conv0.weight.data, self.conv0.bias.data, out,
            H, W, h_out, w_out,
            IC=C_in, OC=oc, pad=self.padding,
        )

        cur = out
        ch, cw = h_out, w_out
        for i in range(n):
            nh = ch + 2 * self.padding - self.kernel_size + 1
            nw = cw + 2 * self.padding - self.kernel_size + 1
            nxt = torch.empty(B, oc, nh, nw, device=x.device, dtype=torch.float32)
            _conv2d_relu_kernel[(B * oc,)](
                cur, self.convs[i].weight.data, self.convs[i].bias.data, nxt,
                ch, cw, nh, nw,
                IC=oc, OC=oc, pad=self.padding,
            )
            cur = nxt
            ch, cw = nh, nw

        total = cur.numel()
        _min_kernel[(triton.cdiv(total, 4096),)](cur, total, BLOCK=4096)
        return cur
