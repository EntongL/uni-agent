import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _convT_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    N, C, K, Ho, Wo, Hout, Wout,
    BM: tl.constexpr, BK: tl.constexpr,
):
    # implicit GEMM for 2D transposed conv (full output, no zero-padding)
    n = tl.program_id(0)
    ho = tl.program_id(1)
    wo = tl.program_id(2)
    oc = tl.program_id(3)

    offs_m = tl.arange(0, BM)
    offs_k = tl.arange(0, BK)

    base_x = x_ptr + n * C * Ho * Wo
    base_w = w_ptr + oc * C * K * K

    acc = tl.zeros((BM,), dtype=tl.float32)
    for c in range(C):
        for ki in range(K):
            for kj in range(K):
                # x spatial index (implicit-GEMM convT indexing)
                h_i = ho * 2 - ki
                w_i = wo * 2 - kj
                m_valid = (offs_m < BM) & (h_i >= 0) & (h_i < Ho) & (w_i >= 0) & (w_i < Wo)
                x = tl.load(base_x + (c * Ho * Wo) + h_i * Wo + (w_i + offs_m), mask=m_valid, other=0.0)
                w = tl.load(base_w + ((c * K + ki) * K + kj) * BM + offs_k)
                acc += tl.sum(x * w, axis=0)

    bias = tl.load(bias_ptr + oc)
    acc = acc + bias

    o_base = out_ptr + (n * K + oc) * Hout * Wout + ho * Wout + wo
    tl.store(o_base + offs_m, acc, mask=offs_m < BM)


@triton.jit
def _relu_pool_kernel(
    in_ptr, out_ptr,
    K, Hout, Wout, Hp, Wp,
    BM: tl.constexpr,
):
    # in: (N,K,Hout,Wout)  out: (N,K//2,Hp,Wp)
    # each program: one (n, oc2) row, loops over all pooled spatial positions
    n = tl.program_id(0)
    oc2 = tl.program_id(1)

    offs_m = tl.arange(0, BM)
    in_base = in_ptr + (n * K + 2 * oc2) * Hout * Wout

    for pp in range(Hp * Wp):
        ph = pp // Wp
        pw = pp % Wp
        # positions (ph*2 + r, pw*2 + c), r,c in {0,1}
        h0 = ph * 2
        w0 = pw * 2
        # row 0 (r=0) and row 1 (r=1), c in {0,1}
        pos = h0 * Wout + (w0 + offs_m)  # offs_m in {0,1,2,3} -> c0row0,c1row0,c0row1,c1row1
        vals = tl.load(in_base + pos, mask=offs_m < 4, other=0.0)
        vals = tl.maximum(vals, 0.0)  # ReLU
        v0 = tl.sum(tl.where(offs_m == 0, vals, 0.0))
        v1 = tl.sum(tl.where(offs_m == 1, vals, 0.0))
        v2 = tl.sum(tl.where(offs_m == 2, vals, 0.0))
        v3 = tl.sum(tl.where(offs_m == 3, vals, 0.0))
        mval = tl.maximum(tl.maximum(v0, v1), tl.maximum(v2, v3))

        out_base = out_ptr + (n * (K // 2) + oc2) * Hp * Wp + ph * Wp + pw
        tl.store(out_base, mval)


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
        N, C, H, W = x.shape
        K = self.deconv.kernel_size
        Kc = K[0] if isinstance(K, (tuple, list)) else K
        Ks = self.deconv.stride
        s = Ks[0] if isinstance(Ks, (tuple, list)) else Ks
        P = self.deconv.padding
        p = P[0] if isinstance(P, (tuple, list)) else P
        OP = self.deconv.output_padding
        op = OP[0] if isinstance(OP, (tuple, list)) else OP
        OC = self.deconv.out_channels

        Hout = (H - 1) * s - 2 * p + Kc + op
        Wout = (W - 1) * s - 2 * p + Kc + op
        Hp = Hout // 2
        Wp = Wout // 2

        x = x.contiguous()
        w = self.deconv.weight
        bias = self.deconv.bias

        BM = 32
        BK = 32
        out = torch.empty((N, OC, Hout, Wout), device=x.device, dtype=x.dtype)
        _convT_kernel[(N, Hout, Wout, OC)](
            x, w, bias, out,
            N, C, Kc, Hout, Wout, Hout, Wout,
            BM=BM, BK=BK,
        )

        pool_out = torch.empty((N, OC // 2, Hp, Wp), device=x.device, dtype=x.dtype)
        _relu_pool_kernel[(N, OC // 2)](
            out, pool_out,
            OC, Hout, Wout, Hp, Wp,
            BM=4,
        )
        return pool_out
