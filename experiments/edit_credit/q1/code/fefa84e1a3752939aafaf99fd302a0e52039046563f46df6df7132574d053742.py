import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton kernels
# ---------------------------------------------------------------------------

@triton.jit
def _relu_kernel(X, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask, other=0.0)
    y = tl.maximum(x, 0.0)
    tl.store(X + offs, y, mask=mask)


@triton.jit
def _conv_transpose2d_kernel(
    X, W, OUT,
    Cin, H, Wd,
    Cout, Kh, Kw,
    OH, OW,
    stride, padding,
    OH_BLK: tl.constexpr, OW_BLK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_oh = tl.program_id(1)
    pid_ow = tl.program_id(2)

    oh0 = pid_oh * OH_BLK
    ow0 = pid_ow * OW_BLK

    ohv = oh0 + tl.arange(0, OH_BLK)
    owv = ow0 + tl.arange(0, OW_BLK)
    ohm = ohv < OH
    owm = owv < OW
    posm = ohm[:, None] & owm[None, :]

    x_base = X + pid_n * Cin * H * Wd
    w_base = W

    for co in range(0, Cout):
        acc = tl.zeros((OH_BLK, OW_BLK), dtype=OUT.dtype.element_ty)
        for ci in range(0, Cin):
            for khv in range(0, Kh):
                for kwv in range(0, Kw):
                    ih = (ohv + khv - padding) // stride
                    iw = (owv + kwv - padding) // stride
                    in_mask = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < Wd)
                    x_off = (ci * H + ih) * Wd + iw
                    x_val = tl.load(x_base + x_off, mask=in_mask, other=0.0)
                    w_off = ((co * Cin + ci) * Kh + khv) * Kw + kwv
                    w_val = tl.load(w_base + w_off)
                    acc += x_val * w_val
        out_off = (co * OH + ohv)[:, None] * OW + owv[None, :]
        tl.store(OUT + pid_n * Cout * OH * OW + out_off, acc, mask=posm)


@triton.jit
def _conv2d_im2col_gemm_kernel(
    X, W, OUT,
    Cin, H, Wd, Cout,
    K, padding,
    KX: tl.constexpr, KY: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    h = pid_h
    w = pid_w

    kx = tl.arange(0, KX)
    ky = tl.arange(0, KY)
    ci = tl.arange(0, Cin)
    co = tl.arange(0, Cout)

    # input patch gather (KX, Cin)
    khx = kx // K
    kwx = kx % K
    ih = h + khx - padding
    iw = w + kwx - padding
    in_mask = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < Wd)
    in_mask = in_mask[:, None] & (ci[None, :] < Cin)
    x_off = (ci[None, :] * H + ih[:, None]) * Wd + iw[:, None]
    x = tl.load(X + pid_n * Cin * H * Wd + x_off, mask=in_mask, other=0.0)

    # weight gather (Cin, KY)
    w_off = (ci[:, None] * Cout * K * K
             + co[None, :] * K * K
             + (ky[None, :] // K) * K
             + (ky[None, :] % K))
    w = tl.load(W + w_off)

    acc = tl.dot(x, w)

    out_off = (co[None, :] * H + h) * Wd + w
    tl.store(OUT + pid_n * Cout * H * Wd + out_off, acc)


# ---------------------------------------------------------------------------
# ModelNew
# ---------------------------------------------------------------------------

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding,
                 output_padding, module_dict):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding
        )
        self.module_dict = nn.ModuleDict(module_dict)

    def forward(self, x):
        dev = x.device
        B, Cin, H, Wd = x.shape
        Cout = self.out_channels
        K = self.kernel_size
        s = self.stride
        p = self.padding
        opad = self.output_padding
        OH = (H - 1) * s - 2 * p + K + opad
        OW = (Wd - 1) * s - 2 * p + K + opad

        x = x.contiguous()
        w_t = self.conv_transpose.weight.data.contiguous()
        b_t = self.conv_transpose.bias.data.contiguous()

        # --- Triton ConvTranspose2d ---
        y = torch.empty((B, Cout, OH, OW), dtype=x.dtype, device=dev)
        grid_t = (B, triton.cdiv(OH, 4), triton.cdiv(OW, 4))
        _conv_transpose2d_kernel[grid_t](
            x, w_t, y, Cin, H, Wd, Cout, K, K, OH, OW, s, p,
            OH_BLK=4, OW_BLK=4,
        )
        y += b_t.reshape(1, Cout, 1, 1)

        # --- module chain ---
        cur = y
        for name, module in self.module_dict.items():
            if isinstance(module, nn.ReLU):
                n_elem = cur.numel()
                _relu_kernel[(triton.cdiv(n_elem, 1024),)](cur, n_elem, BLOCK_SIZE=1024)
            elif isinstance(module, nn.Conv2d):
                cin = module.in_channels
                cout = module.out_channels
                ksz = module.kernel_size
                if isinstance(ksz, (tuple, list)):
                    ksz = ksz[0]
                pad = module.padding
                if isinstance(pad, (tuple, list)):
                    pad = pad[0]
                Hc = cur.shape[2]
                Wc = cur.shape[3]
                KX = triton.next_power_of_2(ksz * ksz)
                KY = triton.next_power_of_2(cout * ksz * ksz)
                out = torch.empty((B, cout, Hc, Wc), dtype=cur.dtype, device=dev)
                w2 = module.weight.data.contiguous()
                b2 = module.bias.data.contiguous()
                grid_c = (B, Hc, Wc)
                _conv2d_im2col_gemm_kernel[grid_c](
                    cur, w2, out, cin, Hc, Wc, cout, ksz, pad,
                    KX=KX, KY=KY,
                )
                out += b2.reshape(1, cout, 1, 1)
                cur = out
            else:
                cur = module(cur)
        return cur
