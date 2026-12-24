import torch
import torch.nn as nn
import triton
import triton.language as tl


# Folded two-stage Conv1d (stride=1, padding=2, K1=K2=5, C1=3, N=64) computed as
# a single Triton GEMM over the composed operator.
#
# Reference:
#   y[b,n,t]  = sum_{c1,k1} W1[n,c1,k1]*x[b,c1,t+P1-k1] + b1[n]
#   out[b,n,t]= sum_{c1,k2} W2[n,c1,k2]*y[b,c1,t+P2-k2] + b2[n]
# Composed with l=k1+k2 (l in [0, KTOT), KTOT=K1+K2-1) and P=P1+P2:
#   out[b,n,t] = sum_{c1,l} C[l,n,c1]*x[b,c1,t+l+P] + D[n]
#   C[l,n,c1] = sum_{k1,k2: k1+k2=l} W1[n,c1,k1]*W2[n,c1,k2]
#   D[n]      = sum_{c1,k2} W2[n,c1,k2]*b1[c1] + b2[n]
#
# G[k,n] = C[(k//C1), n, k%C1] is passed as one dense matrix; the kernel does the
# full contraction in Triton (transpose of x folded into the gather, no host matmul).


@triton.jit
def _folded_conv1d(
    Xp, Gp, Dp, Op,
    M, W, C1, N,
    KTOT, P1C1,
    BLK_M: tl.constexpr, BLK_N: tl.constexpr, BLK_K: tl.constexpr,
):
    # Xp: (B, C1, W) contiguous -> x[b,c1,t] at Xp[b*C1*W + c1*W + t]
    # Gp: (KTOT*C1, N) contiguous -> G[k,n] at Gp[k*N+n], k=l*C1+c1
    # Dp: (N,) bias
    # Op: (B, N, W) contiguous -> out[b,n,t] at Op[b*N*W + n*W + t]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLK_M + tl.arange(0, BLK_M)
    offs_n = pid_n * BLK_N + tl.arange(0, BLK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N

    xb = Xp + offs_m[:, None] * (C1 * W) + offs_n[None, :] * W   # (BM, BN)
    gb = Gp + offs_n * N                                         # (BN, BK)
    acc = tl.zeros((BLK_M, BLK_N), dtype=tl.float32)

    for l in range(0, KTOT):
        t = offs_m - P1C1 + l
        inb = (t >= 0) & (t < W)
        xv = tl.load(xb + t[None, :], mask=inb[None, :], other=0.0)          # (BM, BN)
        gv = tl.load(gb + l * (C1 * N), mask=n_mask[:, None], other=0.0)     # (BN, BK)
        acc = tl.dot(gv, xv, acc)

    bias = tl.load(Dp + offs_n, mask=n_mask, other=0.0)
    acc = acc + bias[None, :]

    ob = Op + offs_m[:, None] * N + offs_n[None, :]
    tl.store(ob, acc.to(Op.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.transpose = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.conv1d = nn.Conv1d(out_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.transpose_dim = transpose_dim

    def forward(self, x):
        W1t = self.transpose.weight          # (N, C1, K1)
        W2t = self.conv1d.weight             # (N, N, K2)
        b1 = self.transpose.bias             # (N,)
        b2 = self.conv1d.bias                # (N,)

        N, C1, K1 = W1t.shape
        K2 = W2t.shape[2]
        B, _, W = x.shape
        dt = x.dtype
        dev = x.device
        P1 = self.transpose.padding[0]
        P2 = self.conv1d.padding[0]
        KTOT = K1 + K2 - 1
        P1C1 = (P1 + P2) * C1

        # C[l,n,c1] = sum_{k1+k2=l} W1[n,c1,k1]*W2[n,c1,k2]  (full 2K-1 taps, no P dependence)
        C = torch.einsum("nca,nca->lac",
                         W1t.reshape(N, C1, 1, K1), W2t.reshape(N, C1, K2, 1))
        G = C.reshape(KTOT * C1, N).contiguous().to(dt)

        D = (torch.einsum("nck,c->n", W2t, b1) + b2).contiguous().to(dt)

        Xt = torch.transpose(x, 1, self.transpose_dim).contiguous()   # (B, C1, W)
        M = B * W
        out = torch.empty((B, N, W), dtype=dt, device=dev)

        BLK_M = 32
        BLK_N = 64
        BLK_K = 32
        grid = (triton.cdiv(M, BLK_M), triton.cdiv(N, BLK_N))
        _folded_conv1d[grid](
            Xt, G, D, out,
            M, W, C1, N,
            KTOT, P1C1,
            BLK_M=BLK_M, BLK_N=BLK_N, BLK_K=BLK_K,
        )
        return out
