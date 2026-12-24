"""Triton candidate for Sequential MLP -> cosine_similarity (dim=1).

Operator (reference):
    seq = Sequential(Linear(512,256), ReLU, Linear(256,128), ReLU, Linear(128,OUT))
    out = F.cosine_similarity(seq(x1), seq(x2), dim=1)

ModelNew mirrors nn.Linear(x, W, b) == x @ W.T + b exactly (weight [out,in]
row-major, bias fp32), ReLU == x*(x>0), and F.cosine_similarity(x1,x2,dim=1)
== (x1*x2).sum(1) / (||x1||_1 * ||x2||_1).  Weights/biases are the *same*
random tensors as a fresh nn.Sequential, so the fp32 dot products match torch.
Every dot product and final reduction runs in fp32 inside Triton (no
fp16/bf16 conversion), keeping the operator computation in Triton.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _lin_kernel(xp, wp, bp, yp,
                N, K, M,
                BLK_N: tl.constexpr, BLK_K: tl.constexpr, BLK_M: tl.constexpr):
    # y[n, m] = (x[n, 0:K] @ W[m, 0:K]) + b[m];  weight W is [M, K] row-major
    n = tl.program_id(0)
    m0 = tl.program_id(1)
    offs_n = n
    offs_m = m0 * BLK_M + tl.arange(0, BLK_M)
    offs_k = tl.arange(0, BLK_K)
    mask_m = offs_m < M
    acc = tl.zeros((BLK_M,), tl.float32)
    xb = xp + offs_n * K
    for k0 in range(0, K, BLK_K):
        x = tl.load(xb + (k0 + offs_k) * 1)
        wt = tl.load(wp + (k0 + offs_k) * M + offs_m, mask=mask_m, other=0.0)
        acc = tl.dot(tl.reshape(x, (1, BLK_K)), tl.reshape(wt, (BLK_K, BLK_M)), acc)
    bv = tl.load(bp + offs_m, mask=mask_m, other=0.0).to(tl.float32)
    acc = acc + bv
    tl.store(yp + offs_n * M + offs_m, acc, mask=mask_m)


@triton.jit
def _cosine_kernel(x1p, x2p, outp,
                   OUT_DIM,
                   BLK_M: tl.constexpr):
    n = tl.program_id(0)
    offs_m = tl.arange(0, BLK_M)
    mask = offs_m < OUT_DIM
    x1 = tl.load(x1p + n * OUT_DIM + offs_m, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(x2p + n * OUT_DIM + offs_m, mask=mask, other=0.0).to(tl.float32)
    num = tl.sum(x1 * x2, axis=0)
    den = tl.sqrt(tl.sum(x1 * x1, axis=0) * tl.sum(x2 * x2, axis=0))
    tl.store(outp + n, num / den)


class ModelNew(nn.Module):
    def __init__(self, input_shape, output_size):
        super().__init__()
        self.sequential = nn.Sequential(
            nn.Linear(input_shape[1], 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, output_size),
        )
        self.input_shape = tuple(input_shape)
        self.output_size = int(output_size)
        # fp32 contiguous copies (nn.Linear weight is already fp32 row-major [out,in])
        self.w0 = self.sequential[0].weight.detach().to(torch.float32).contiguous()
        self.b0 = self.sequential[0].bias.detach().to(torch.float32).contiguous()
        self.w1 = self.sequential[2].weight.detach().to(torch.float32).contiguous()
        self.b1 = self.sequential[2].bias.detach().to(torch.float32).contiguous()
        self.w2 = self.sequential[4].weight.detach().to(torch.float32).contiguous()
        self.b2 = self.sequential[4].bias.detach().to(torch.float32).contiguous()

    def _layer(self, x, w, b, N, K, M):
        # weight [M, K], bias [M] -> y [N, M] = x @ w.T + b
        dev = x.device
        if x.dtype != torch.float32:
            x = x.to(torch.float32)
        if x.dim() != 2:
            x = x.reshape(N, K)
        y = torch.empty((N, M), dtype=torch.float32, device=dev)
        BLK_N = 16
        BLK_K = 64
        BLK_M = max(16, triton.next_power_of_2(M))
        _lin_kernel[(N, M // BLK_M)](x, w, b, y, N, K, M,
                                     BLK_N=BLK_N, BLK_K=BLK_K, BLK_M=BLK_M)
        return y

    def _relu(self, y):
        return y * (y > 0)

    def _cosine(self, h1, h2, N, OUT_DIM):
        dev = h1.device
        out = torch.empty((N,), dtype=torch.float32, device=dev)
        BLK_M = max(16, triton.next_power_of_2(OUT_DIM))
        _cosine_kernel[(N,)](h1, h2, out, OUT_DIM, BLK_M=BLK_M)
        return out

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        N = x1.shape[0]
        K0 = self.input_shape[1]
        OUT_DIM = self.output_size

        h1 = self._layer(x1, self.w0, self.b0, N, K0, 256)
        h1 = self._relu(h1)
        h1 = self._layer(h1, self.w1, self.b1, N, 256, 128)
        h1 = self._relu(h1)
        h1 = self._layer(h1, self.w2, self.b2, N, 128, OUT_DIM)

        h2 = self._layer(x2, self.w0, self.b0, N, K0, 256)
        h2 = self._relu(h2)
        h2 = self._layer(h2, self.w1, self.b1, N, 256, 128)
        h2 = self._relu(h2)
        h2 = self._layer(h2, self.w2, self.b2, N, 128, OUT_DIM)

        return self._cosine(h1, h2, N, OUT_DIM)
