import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_kernel(x_ptr, y_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    x = tl.clamp(x, -1.0, 1.0)
    y = tl.acos(x)
    tl.store(y_ptr + offs, y, mask=mask)


@triton.jit
def _convT_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                  N, C, H, W, Hout, Wout,
                  stride, pad, K, K2, COUT,
                  BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m = pid_m * BM + tl.arange(0, BM)
    n = pid_n * BN + tl.arange(0, BN)

    mvalid = m < N * Hout * Wout
    nw = (m // Wout) % Wout
    nh = (m // (Wout * Wout)) % Hout
    nbatch = m // (Wout * Wout)
    nco = n // K2
    nk = n % K2
    kcw = nk % K
    kch = nk // K

    ih = nh * stride - pad + kch
    iw = nw * stride - pad + kcw

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for ic in tl.range(0, C):
        xaddr = nbatch * C * H * W + (ic * H + ih) * W + iw
        xok = mvalid & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
        xvals = tl.load(x_ptr + xaddr, mask=xok, other=0.0)
        waddr = ic * COUT * K2 + nco * K2 + nk
        wvals = tl.load(w_ptr + waddr)
        acc += xvals * wvals

    bias = tl.load(b_ptr + nco)
    acc += bias

    oaddr = (nbatch * COUT + nco) * Hout * Wout + nh * Wout + nw
    tl.store(out_ptr + oaddr, acc, mask=mvalid)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding

        self.register_buffer(
            'w', torch.empty((in_channels, out_channels, kernel_size, kernel_size),
                             dtype=torch.float32, device='cpu')
        )
        self.register_buffer(
            'b', torch.zeros((out_channels,), dtype=torch.float32, device='cpu')
        )

        std = 1.0 / (kernel_size * kernel_size * in_channels) ** 0.5
        with torch.no_grad():
            self.w.normal_(0.0, std)
            self.b.normal_(0.0, std)

    def forward(self, x):
        x = x.contiguous()
        device = x.device
        N, C, H, W = x.shape
        K = self.kernel_size
        K2 = K * K
        COUT = self.out_channels
        stride = self.stride
        pad = self.padding
        opad = self.output_padding

        Hout = (H - 1) * stride - 2 * pad + K + opad
        Wout = (W - 1) * stride - 2 * pad + K + opad

        y = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 1024
        _acos_kernel[(triton.cdiv(numel, BLOCK),)](x, y, numel, BLOCK_SIZE=BLOCK)

        out = torch.empty((N, COUT, Hout, Wout), dtype=torch.float32, device=device)
        w_dev = self.w.to(device=device, dtype=torch.float32)
        b_dev = self.b.to(device=device, dtype=torch.float32)

        BM = 32
        BN = 8
        total_m = N * Hout * Wout
        grid = (triton.cdiv(total_m, BM), COUT * K2 // BN)
        _convT_kernel[grid](y, w_dev, b_dev, out,
                            N, C, H, W, Hout, Wout,
                            stride, pad, K, K2, COUT,
                            BM=BM, BN=BN)
        return out
