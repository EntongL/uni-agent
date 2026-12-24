import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv_t_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                   N, C, Ho, Wo, H, W,
                   kH, kW, stride, pad,
                   OC, OC_stride,
                   BH, BW,
                   KC: tl.constexpr,
                   KC_H: tl.constexpr,
                   KC_W: tl.constexpr,
                   KC_I: tl.constexpr,
                   KC_O: tl.constexpr):
    # Fused ConvTranspose2d + ReLU.
    # Each program computes one (n, co) output channel image of size (Ho, Wo),
    # tile (BH, BW).  For every output position we sum the 2D contributions
    #   sum over (ci, kh, kw) with the receptive-window mapping
    #   in_y = (out_y - pad + kh) // stride   (integer floor division)
    # which is exactly the PyTorch transposed-conv (group=1) definition.
    # Weights are pre-flipped in __init__ so the mapping is direct.
    # ReLU is applied in-kernel because the following nn.ReLU is fused here.
    pid_n = tl.program_id(0)
    pid_co = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)

    base_x = x_ptr + pid_n * C * H * W
    base_w = w_ptr + pid_co * OC_stride

    for oy in range(pid_h * BH, (pid_h + 1) * BH, BH):
        oyv = oy + tl.arange(0, BH)
        for ox in range(pid_w * BW, (pid_w + 1) * BW, BW):
            oxv = ox + tl.arange(0, BW)

            acc = tl.zeros((BH, BW), dtype=x_ptr.dtype.element_ty)
            for kc in tl.static_range(KC):
                ci = kc // KC_H // KC_W
                kh = (kc // KC_W) % KC_H
                kw = kc % KC_W

                in_y = (oyv - pad + kh) // stride
                in_x = (oxv - pad + kw) // stride

                m = (in_y >= 0) & (in_y < H) & (in_x >= 0) & (in_x < W)

                wv = tl.load(base_w + ci * KC_H * KC_W + kh * KC_W + kw)
                xv = tl.load(base_x + ci * H * W + in_y * W + in_x, mask=m, other=0.0)
                acc += xv * wv

            acc += tl.load(b_ptr + pid_co)
            acc = tl.maximum(acc, 0.0)  # fused ReLU

            om = (oyv < Ho) & (oxv < Wo)
            out_base = out_ptr + (pid_n * OC + pid_co) * Ho * Wo
            tl.store(out_base + oyv * Wo + oxv, acc, mask=om)


@triton.jit
def _maxpool_kernel(x_ptr, out_ptr,
                    N, C, Ho, Wo, H, W,
                    BS, BS_W,
                    K: tl.constexpr):
    # 2x2 max-pool with stride 2 over (Ho, Wo) -> (H, W), channel-wise.
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_s = tl.program_id(2)

    base = x_ptr + (pid_n * C + pid_c) * Ho * Wo
    obase = out_ptr + (pid_n * C + pid_c) * H * W

    for oy in range(pid_s * BS, (pid_s + 1) * BS, BS):
        oyv = oy + tl.arange(0, BS)
        for ox in range(pid_s * BS_W, (pid_s + 1) * BS_W, BS_W):
            oxv = ox + tl.arange(0, BS_W)
            # 2x2 window: rows oy*2, oy*2+1 ; cols ox*2, ox*2+1
            v00 = tl.load(base + (oyv * 2) * Wo + (oxv * 2))
            v01 = tl.load(base + (oyv * 2) * Wo + (oxv * 2 + 1))
            v10 = tl.load(base + (oyv * 2 + 1) * Wo + (oxv * 2))
            v11 = tl.load(base + (oyv * 2 + 1) * Wo + (oxv * 2 + 1))
            m = tl.maximum(tl.maximum(v00, v01), tl.maximum(v10, v11))
            tl.store(obase + oyv * W + oxv, m)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding,
                 output_padding, bias):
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

        # Materialize the transposed-conv weights once, pre-flipped so the
        # Triton receptive-window mapping is direct (matches PyTorch output).
        self._kc = in_channels * kernel_size * kernel_size
        self._kc_h = kernel_size
        self._kc_w = kernel_size
        self._kc_i = in_channels
        self._kc_o = out_channels
        self._oc_stride = in_channels * kernel_size * kernel_size

        with torch.no_grad():
            w = self.deconv.weight  # (OC, IC, kH, kW)
            self._w = w.flip(-1, -2).contiguous()
            if self.deconv.bias is not None:
                self._b = self.deconv.bias.contiguous()
            else:
                self._b = torch.zeros(out_channels, dtype=w.dtype, device=w.device)

    def forward(self, x):
        N, C, H, W = x.shape
        kH = k = self._kc_h
        kW = self._kc_w
        stride = self.deconv.stride[0]
        pad = self.deconv.padding[0]
        opad = self.deconv.output_padding[0]
        OC = self._kc_o

        Ho = (H - 1) * stride - 2 * pad + kH + opad
        Wo = (W - 1) * stride - 2 * pad + kW + opad
        Hp = Ho // 2
        Wp = Wo // 2

        dtype = x.dtype
        device = x.device
        x = x.contiguous()

        mid = torch.empty((N, OC, Ho, Wo), dtype=dtype, device=device)
        BH, BW = 8, 8
        grid = (N, OC, Ho // BH, Wo // BW)
        _conv_t_kernel[grid](
            x, self._w, self._b, mid,
            N, C, Ho, Wo, H, W,
            kH, kW, stride, pad,
            OC, self._oc_stride,
            BH, BW,
            KC=self._kc, KC_H=kH, KC_W=kW, KC_I=C, KC_O=OC,
        )

        out = torch.empty((N, OC, Hp, Wp), dtype=dtype, device=device)
        BS, BS_W = 16, 16
        grid2 = (N, OC, Hp // BS, Wp // BS_W)
        _maxpool_kernel[grid2](mid, out, N, OC, Ho, Wo, Hp, Wp, BS, BS_W, K=2)
        return out
