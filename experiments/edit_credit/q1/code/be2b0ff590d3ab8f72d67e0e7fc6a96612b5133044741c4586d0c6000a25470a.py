import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_double_linear(X, W1, B1, W2, B2, OUT,
                         M, N, K,
                         H: tl.constexpr,
                         BM: tl.constexpr, BN: tl.constexpr,
                         BH: tl.constexpr, BK1: tl.constexpr):
    # OUT[m, n] = sum_h ( sum_k X[m,k]*W1[h,k] + B1[h] ) * W2[n,h] + B2[n]
    # all math in float64 for accuracy vs fp32 torch.matmul reference.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_h = tl.arange(0, BH)
    offs_k = tl.arange(0, BK1)

    acc = tl.zeros((BM, BN), dtype=tl.float64)
    for h0 in range(0, H, BH):
        hs = h0 + offs_h
        hsm = hs < H
        hs = tl.where(hsm, hs, 0)

        # h_row[m, h] = sum_k X[m, k] * W1[h, k] + B1[h]
        h_row = tl.zeros((BM, BH), dtype=tl.float64)
        x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
        w1_ptrs = W1 + hs[None, :] * K + offs_k[:, None]
        for k0 in range(0, K, BK1):
            kk = k0 + offs_k
            x = tl.load(x_ptrs, mask=(kk < K)[None, :]).to(tl.float64)
            w1 = tl.load(w1_ptrs, mask=(kk < K)[:, None] & hsm[None, :]).to(tl.float64)
            h_row += tl.sum(x[:, :, None] * w1[None, :, :], 1)
            x_ptrs += BK1
            w1_ptrs += BK1
        bias1 = tl.load(B1 + hs, mask=hsm, other=0.0).to(tl.float64)
        h_row = h_row + bias1[None, :]

        # acc[m, n] += sum_h h_row[m, h] * W2[n, h]
        w2_ptrs = W2 + offs_n[None, :] * H + hs[:, None]
        w2 = tl.load(w2_ptrs, mask=hsm[:, None] & hsm[None, :]).to(tl.float64)
        acc += tl.sum(h_row[:, None, :] * w2[None, :, :], 2)

    bias2 = tl.load(B2 + offs_n).to(tl.float64)
    acc = acc + bias2[None, :]

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_features, hidden_features, output_features):
        super().__init__()
        self.weight1 = nn.Parameter(torch.randn(hidden_features, input_features))
        self.bias1 = nn.Parameter(torch.randn(hidden_features))
        self.weight2 = nn.Parameter(torch.randn(output_features, hidden_features))
        self.bias2 = nn.Parameter(torch.randn(output_features))

    def forward(self, x):
        M, K = x.shape
        H = self.weight1.shape[0]
        N = self.weight2.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM, BN, BH = 32, 32, 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_double_linear[grid](
            x, self.weight1, self.bias1, self.weight2, self.bias2, out,
            M, N, K,
            H=H, BM=BM, BN=BN, BH=BH, BK1=K,
        )
        return out
