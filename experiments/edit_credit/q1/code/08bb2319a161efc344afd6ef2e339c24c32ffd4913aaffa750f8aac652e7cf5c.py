"""Triton candidate: Sequential(Linear 512->256 ReLU, Linear 256->128 ReLU,
Linear 128->OUT) applied to both inputs, then cosine_similarity(dim=1).

Every Linear is a real fp32 tl.dot GEMM (nn.Linear == x @ W.T + b, W is [out,in]
row-major); ReLU is x*(x>0); cosine is dot/(norm*norm) with the final
reduction + sqrt in Triton.  BLK_N/BLK_K/BLK_M are chosen as >=16 multiples so
the tl.dot tile shapes are valid on the backend (lhs (BLK_N,BLK_K) @
(BLK_K,BLK_M)); batch rows are padded with an in-bounds N-mask (never other=).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


def _blk_m(M):
    """Multiple of 16 (>=16) covering OUT_DIM, for a valid tl.dot tile."""
    if M <= 16:
        return 16
    if M % 16 == 0:
        return M
    return triton.next_power_of_2(M)


@triton.jit
def _lin_kernel(xp, wp, bp, yp,
                N, K, M,
                BLK_N: tl.constexpr, BLK_K: tl.constexpr, BLK_M: tl.constexpr):
    # y[n, m] = sum_k x[n, k] * W[m, k] + b[m];  W is [M, K] row-major, fp32.
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    r0 = pid_n * BLK_N
    rn = r0 + tl.arange(0, BLK_N)
    offs_m = pid_m * BLK_M + tl.arange(0, BLK_M)
    rk = tl.arange(0, BLK_K)
    msk_r = rn < N

    xb = xp + rn[:, None] * K + rk[None, :]
    x = tl.load(xb, mask=msk_r[:, None], other=0.0).to(tl.float32)
    x = tl.where(msk_r[:, None], x, 0.0)

    acc = tl.zeros((BLK_N, BLK_M), tl.float32)
    for k0 in tl.static_range(0, K, BLK_K):
        wt = tl.load(wp + (k0 + rk[None, :]) * M + offs_m[:, None]).to(tl.float32)
        acc = tl.dot(x, wt, acc)

    bv = tl.load(bp + offs_m).to(tl.float32)
    acc = acc + bv[None, :]
    tl.store(yp + rn[:, None] * M + offs_m[None, :], acc, mask=msk_r[:, None])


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
        self.w0 = self.sequential[0].weight.detach().to(torch.float32).contiguous()
        self.b0 = self.sequential[0].bias.detach().to(torch.float32).contiguous()
        self.w1 = self.sequential[2].weight.detach().to(torch.float32).contiguous()
        self.b1 = self.sequential[2].bias.detach().to(torch.float32).contiguous()
        self.w2 = self.sequential[4].weight.detach().to(torch.float32).contiguous()
        self.b2 = self.sequential[4].bias.detach().to(torch.float32).contiguous()

    def _layer(self, x, w, b, N, K, M):
        # weight [M, K], bias [M] -> y [N, M] = x @ w.T + b   (fp32 tl.dot)
        dev = x.device
        x = x.reshape(N, K)
        if x.dtype != torch.float32:
            x = x.to(torch.float32)
        y = torch.empty((N, M), dtype=torch.float32, device=dev)
        BLK_N = 16
        BLK_K = 64
        BLK_M = _blk_m(M)
        grid = (triton.cdiv(N, BLK_N), M // BLK_M)
        _lin_kernel[grid](x, w, b, y, N, K, M,
                          BLK_N=BLK_N, BLK_K=BLK_K, BLK_M=BLK_M)
        return y

    def _relu(self, y):
        return y * (y > 0)

    def _cosine(self, h1, h2, N, OUT_DIM):
        dev = h1.device
        out = torch.empty((N,), dtype=torch.float32, device=dev)
        BLK_M = _blk_m(OUT_DIM)
        _cosine_kernel[(N,)](h1, h2, out, OUT_DIM, BLK_M=BLK_M)
        return out

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        N = x1.shape[0]
        K0 = self.input_shape[1]
        OUT_DIM = self.output_size

        h1 = self._relu(self._layer(x1, self.w0, self.b0, N, K0, 256))
        h1 = self._relu(self._layer(h1, self.w1, self.b1, N, 256, 128))
        h1 = self._layer(h1, self.w2, self.b2, N, 128, OUT_DIM)

        h2 = self._relu(self._layer(x2, self.w0, self.b0, N, K0, 256))
        h2 = self._relu(self._layer(h2, self.w1, self.b1, N, 256, 128))
        h2 = self._layer(h2, self.w2, self.b2, N, 128, OUT_DIM)

        return self._cosine(h1, h2, N, OUT_DIM)
