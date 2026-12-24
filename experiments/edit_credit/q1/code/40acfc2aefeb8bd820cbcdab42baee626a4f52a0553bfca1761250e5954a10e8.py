import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ---------- Kernel 1: fused clamp + acos ----------
@triton.jit
def _acos_clamp_kernel(X, Out, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(X + offs, mask=mask)
    xc = tl.clamp(x, -1.0, 1.0)
    xc = tl.minimum(tl.maximum(xc, -0.99999994), 0.99999994)
    r = tl.acos(xc)
    tl.store(Out + offs, r, mask=mask)


# ---------- Kernel 2: ConvTranspose2d (no bias) per (b, co) ----------
@triton.jit
def _conv_t_kernel(A, W, OUT,
                   N, C_in, H_in, W_in,
                   C_out, K, S, P, OP,
                   H_out, W_out,
                   BM: tl.constexpr):
    b = tl.program_id(0)
    co = tl.program_id(1)

    out_base = (b * C_out + co) * H_out * W_out
    krange = tl.arange(0, K)
    a2 = krange[:, None] + krange[None, :]

    for i in tl.range(0, C_in * H_in * W_in, BM):
        offs = i + tl.arange(0, BM)
        t = offs
        in_w = t % W_in
        t1 = t // W_in
        in_h = t1 % H_in
        cin = t1 // H_in

        oh = in_h * S - P + krange[:, None] + OP  # [K,1]
        ow = in_w * S - P + krange[None, :] + OP  # [1,K]

        # activation values [BM]
        val = tl.load(A + ((b * C_in + cin) * H_in + in_h) * W_in + in_w)

        # weight [cin,kh,kw] (co fixed)
        wkx = tl.load(W + (co * C_in + cin) * K * K + a2)  # [K,K]

        contrib = (val[:, None, None].to(tl.float32) * wkx[None, :, :])  # [BM,K,K]

        idx3 = (oh[None, :, None] * W_out + ow[None, None, :]) * BM + offs[:, None, None]
        valid = (oh[None, :, None] >= 0) & (oh[None, :, None] < H_out) & \
                (ow[None, None, :] >= 0) & (ow[None, None, :] < W_out) & \
                (offs[:, None, None] < (C_in * H_in * W_in))

        tl.atomic_add(OUT + out_base + idx3, contrib, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding,
            output_padding=output_padding, bias=False
        )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding

    def forward(self, x):
        N, C_in, H_in, W_in = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        S = self.stride
        P = self.padding
        OP = self.output_padding
        H_out = (H_in - 1) * S - 2 * P + K + OP
        W_out = (W_in - 1) * S - 2 * P + K + OP
        dev = x.device

        xf = x.float()
        xflat = xf.reshape(-1)
        n_elem = xflat.numel()

        act = torch.empty_like(xf)
        BLOCK = 256
        grid1 = (triton.cdiv(n_elem, BLOCK),)
        _acos_clamp_kernel[grid1](xflat, act.reshape(-1), n_elem, BLOCK_SIZE=BLOCK)

        wbuf = self.conv_transpose.weight
        out = torch.zeros((N, C_out, H_out, W_out), dtype=torch.float32, device=dev)

        BM = 64
        grid2 = (N, C_out)
        _conv_t_kernel[grid2](
            act, wbuf, out,
            N, C_in, H_in, W_in,
            C_out, K, S, P, OP,
            H_out, W_out,
            BM=BM,
        )

        return out.to(x.dtype)
