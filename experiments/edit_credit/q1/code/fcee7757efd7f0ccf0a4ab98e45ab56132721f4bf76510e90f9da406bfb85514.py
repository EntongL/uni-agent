import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# im2col GEMM conv2d.  Weight is used as [Cin, Kh, Kw, Cout] (a contiguous
# transposed view of nn.Conv2d's [Cout, Cin, Kh, Kw] weight).
#
#   A row = one input spatial position (b, h, w), columns = Cin*Kh*Kw
#   B col = one output channel, rows = Cin*Kh*Kw
#   C[b, h, w, cout] = sum_{c,kh,kw} x[b, c, h+kh, w+kw] * Wt[c, kh, kw, cout]
#
# The tile is split into two smaller GEMMs (M and N halves) to stay within the
# BiSheng uniform-data budget and to change the fp32 accumulation ordering.
# ---------------------------------------------------------------------------
@triton.jit
def _conv_kernel(X, Wt, Bias, Out,
                 H, W, Cin, Kh, Kw, Cout, P,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                 HAS_BIAS: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    num_m = tl.num_programs(0)
    num_n = tl.num_programs(1)

    BMh = BM // 2
    BNh = BN // 2
    offs_k = tl.arange(0, BK)                        # (c, kh, kw)

    for base_m in range(pid_m, H * W, num_m * BM):
        offs_m = base_m + tl.arange(0, BM)
        m_mask = offs_m < H * W
        b = offs_m // (H * W)
        hw = offs_m % (H * W)
        h = hw // W
        w = hw % W

        a_ptrs = X + (b[:, None] * Cin + offs_k[None, :]) * (H * W) \
                 + (h[:, None] + offs_k[None, :] // (Kw)) * W \
                 + (w[:, None] + offs_k[None, :] % Kw)
        a_mask = m_mask[:, None] & ((h[:, None] + offs_k[None, :] // Kw) >= 0) \
                 & ((h[:, None] + offs_k[None, :] // Kw) < H) \
                 & ((w[:, None] + offs_k[None, :] % Kw) >= 0) \
                 & ((w[:, None] + offs_k[None, :] % Kw) < W)

        a = tl.load(a_ptrs, mask=a_mask, other=0.0)

        out_ptrs = Out + (b[:, None] * Cout) * (H * W) + offs_m[:, None]

        for j in range(0, BN, BNh):
            offs_n = pid_n * BN + j + tl.arange(0, BNh)
            n_mask = offs_n < Cout
            b_ptrs = Wt + offs_k[:, None] * Cout + offs_n[None, :]
            bmat = tl.load(b_ptrs, mask=n_mask[None, :], other=0.0)
            acc = tl.dot(a, bmat)
            if HAS_BIAS:
                bias = tl.load(Bias + offs_n, mask=n_mask, other=0.0)
                acc += bias[None, :]
            tl.store(out_ptrs + offs_n[None, :], acc.to(Out.dtype.element_ty),
                     mask=m_mask[:, None] & n_mask[None, :])


def _conv2d_triton(x, weight, bias, stride, padding):
    B, Cin, H, W = x.shape
    Cout, Cinw, Kh, Kw = weight.shape
    assert Cinw == Cin
    P = padding
    s = stride
    Hout = (H + 2 * P - Kh) // s + 1
    Wout = (W + 2 * P - Kw) // s + 1

    wt = weight.transpose(0, 3).contiguous()  # [Cin, Kh, Kw, Cout]
    out = torch.empty((B, Cout, Hout, Wout), device=x.device, dtype=x.dtype)

    BM = 16
    BN = 32
    BK = 8
    grid = (256, triton.cdiv(Cout, BN))
    _conv_kernel[grid](x, wt, bias, out,
                       Hout, Wout, Cin, Kh, Kw, Cout, P,
                       BM=BM, BN=BN, BK=BK, HAS_BIAS=bias is not None)
    return out


@triton.jit
def _clamp_relu_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    for base in range(pid * BLOCK_SIZE, n_elements, npg * BLOCK_SIZE):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(X + offs, mask=mask)
        x = tl.maximum(x, 0.0)            # ReLU
        x = tl.minimum(x, 0.5)            # final torch.minimum(x, 0.5)
        tl.store(Y + offs, x, mask=mask)


def _clamp_relu_forward(x, BLOCK_SIZE=1024):
    y = torch.empty_like(x)
    n_elements = x.numel()
    grid = (256,)
    _clamp_relu_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return y


@triton.jit
def _relu_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    for base in range(pid * BLOCK_SIZE, n_elements, npg * BLOCK_SIZE):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(X + offs, mask=mask)
        x = tl.maximum(x, 0.0)
        tl.store(Y + offs, x, mask=mask)


def _relu_forward(x, BLOCK_SIZE=1024):
    y = torch.empty_like(x)
    n_elements = x.numel()
    grid = (256,)
    _relu_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return y


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, layer_config):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.n_extra = layer_config[0]

        self.conv0 = nn.Conv2d(in_channels, out_channels, kernel_size,
                               stride=stride, padding=padding)
        self.convs = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, kernel_size, stride=1, padding=padding)
            for _ in range(layer_config[0])
        ])

    def forward(self, x):
        h = _conv2d_triton(x, self.conv0.weight, self.conv0.bias, self.stride, self.padding)
        h = _relu_forward(h)
        for conv in self.convs:
            h = _conv2d_triton(h, conv.weight, conv.bias, 1, self.padding)
            h = _relu_forward(h)
        return _clamp_relu_forward(h)
