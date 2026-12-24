import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Conv2d forward as an implicit GEMM.  Each program computes one (M x N) tile of
# output pixels x output channels for a single batch element.  The K dimension
# (c_in * k_h * k_w) is processed in 16-wide chunks.  All broadcast / dot dims
# are multiples of 16, which the Ascend backend requires.
# ---------------------------------------------------------------------------
@triton.jit
def _conv2d_fwd(X, W, Bias, Out,
                C_in: tl.constexpr, C_out: tl.constexpr,
                H_in: tl.constexpr, W_in: tl.constexpr,
                H_out: tl.constexpr, W_out: tl.constexpr,
                KH: tl.constexpr, KW: tl.constexpr, PAD: tl.constexpr,
                KTOT: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m = pid_m * BM + tl.arange(0, BM)
    n = pid_n * BN + tl.arange(0, BN)
    m_mask = m < H_out * W_out
    ho = m // W_out
    wo = m % W_out

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, KTOT, BK):
        k = k0 + tl.arange(0, BK)
        k_mask = k < KTOT
        ci = k // (KH * KW)
        rem = k % (KH * KW)
        kh = rem // KW
        kw = rem % KW
        h_in = ho[:, None] + kh[None, :] - PAD            # [BM, BK]
        w_in = wo[:, None] + kw[None, :] - PAD            # [BM, BK]
        spatial = h_in * W_in + w_in
        valid = (h_in >= 0) & (h_in < H_in) & (w_in >= 0) & (w_in < W_in) & k_mask[None, :]
        # X[c, h_in, w_in]  ->  [BK, BM]
        a_addr = (ci[None, :] * (H_in * W_in) + spatial)
        a = tl.load(X + a_addr, mask=valid, other=0.0)
        a = tl.trans(a)                                    # [BM, BK]
        # W[n, c, kh, kw] -> W[n, k]
        w_addr = n[:, None] * KTOT + k[None, :]
        wv = tl.load(W + w_addr, mask=k_mask[None, :], other=0.0)
        acc = tl.dot(a, wv, acc)

    bias = tl.load(Bias + n)
    acc = acc + bias[None, :]

    out_addr = n[None, :] * (H_out * W_out) + m[:, None]
    tl.store(Out + out_addr, acc, mask=m_mask[:, None])


@triton.jit
def _relu_kernel(X, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    tl.store(X + offs, tl.maximum(x, 0.0), mask=mask)


@triton.jit
def _minimum_scalar_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr, VAL: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.minimum(x, VAL)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, layer_config):
        super().__init__()
        layers = []
        layers.append(nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding))
        layers.append(nn.ReLU())
        for i in range(layer_config[0]):
            layers.append(nn.Conv2d(out_channels, out_channels, kernel_size, stride=1, padding=padding))
            layers.append(nn.ReLU())
        self.seq = nn.Sequential(*layers)

    def _conv(self, x, conv):
        B, C_in, H_in, W_in = x.shape
        C_out = conv.out_channels
        KH = KW = int(conv.kernel_size[0])
        PAD = int(conv.padding[0])
        H_out = (H_in + 2 * PAD - KH) // int(conv.stride[0]) + 1
        W_out = (W_in + 2 * PAD - KW) // int(conv.stride[1]) + 1
        KTOT = C_in * KH * KW
        BM = BN = 16
        BK = 16
        wv = conv.weight.permute(0, 1, 2, 3).reshape(C_out, KTOT).contiguous()
        out = torch.empty((B, C_out, H_out, W_out), device=x.device, dtype=x.dtype)
        grid = ((H_out * W_out + BM - 1) // BM, (C_out + BN - 1) // BN)
        for b in range(B):
            _conv2d_fwd[grid](x[b], wv, conv.bias, out[b],
                              C_in=C_in, C_out=C_out, H_in=H_in, W_in=W_in,
                              H_out=H_out, W_out=W_out, KH=KH, KW=KW, PAD=PAD,
                              KTOT=KTOT, BM=BM, BN=BN, BK=BK, num_warps=4)
        return out

    def _relu(self, x):
        N = x.numel()
        B = 1024
        _relu_kernel[(triton.cdiv(N, B),)](x, N, BLOCK_SIZE=B)
        return x

    def forward(self, x):
        convs = [m for m in self.seq if isinstance(m, nn.Conv2d)]
        y = x
        for conv in convs:
            y = self._conv(y, conv)
            y = self._relu(y)
        out = torch.empty_like(y)
        N = y.numel()
        B = 1024
        _minimum_scalar_kernel[(triton.cdiv(N, B),)](y, out, N, BLOCK_SIZE=B, VAL=0.5)
        return out
