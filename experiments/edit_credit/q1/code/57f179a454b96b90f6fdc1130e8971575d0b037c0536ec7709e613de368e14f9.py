import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _seq_cosine_kernel(
    X1p, X2p,
    W0p, B0p, W2p, B2p, W4p, B4p,
    Outp,
    K: tl.constexpr, H1: tl.constexpr, H2: tl.constexpr, N: tl.constexpr,
    BK: tl.constexpr, BN: tl.constexpr,
    eps: tl.constexpr,
):
    row = tl.program_id(0)
    x1 = X1p + row * K
    x2 = X2p + row * K
    dt = X1p.dtype.element_ty

    # ---- layer 1: h1 = relu(x @ W0^T + b0) ; W0 passed as nn.Linear weight (H1, K) ----
    # weight[o, k] is at offset o*K + k (row-major, stride K)
    h1_1 = tl.zeros((H1,), dtype=dt)
    h1_2 = tl.zeros((H1,), dtype=dt)
    oh1 = tl.arange(0, H1)
    for ks in range(0, K, BK):
        kc = ks + tl.arange(0, BK)
        m1 = kc < K
        xv1 = tl.load(x1 + kc, mask=m1, other=0.0)
        xv2 = tl.load(x2 + kc, mask=m1, other=0.0)
        w0c = tl.load(W0p + oh1[:, None] * K + kc[None, :], mask=m1[None, :], other=0.0)
        h1_1 += tl.sum(w0c * xv1[None, :], axis=1)
        h1_2 += tl.sum(w0c * xv2[None, :], axis=1)
    b0 = tl.load(B0p + oh1)
    h1_1 = tl.maximum(h1_1 + b0, 0.0)
    h1_2 = tl.maximum(h1_2 + b0, 0.0)

    # ---- layer 2: h2 = relu(h1 @ W2^T + b2) ; W2 passed as nn.Linear weight (H2, H1) ----
    oh2 = tl.arange(0, H2)
    w2 = tl.load(W2p + oh2[:, None] * H1 + oh1[None, :])
    h2_1 = tl.sum(w2 * h1_1[None, :], axis=1)
    h2_2 = tl.sum(w2 * h1_2[None, :], axis=1)
    b2 = tl.load(B2p + oh2)
    h2_1 = tl.maximum(h2_1 + b2, 0.0)
    h2_2 = tl.maximum(h2_2 + b2, 0.0)

    # ---- layer 3: o = h2 @ W4^T + b4 ; W4 passed as nn.Linear weight (N, H2) ----
    jn = tl.arange(0, BN)
    m3 = jn < N
    w4 = tl.load(W4p + jn[:, None] * H2 + oh2[None, :], mask=m3[:, None], other=0.0)
    o1 = tl.sum(w4 * h2_1[None, :], axis=1)
    o2 = tl.sum(w4 * h2_2[None, :], axis=1)
    b4 = tl.load(B4p + jn, mask=m3, other=0.0)
    o1 = o1 + b4
    o2 = o2 + b4
    o1 = tl.where(m3, o1, 0.0)
    o2 = tl.where(m3, o2, 0.0)

    # ---- cosine similarity over the N-dim vectors ----
    num = tl.sum(o1 * o2)
    na = tl.sqrt(tl.sum(o1 * o1))
    nb = tl.sqrt(tl.sum(o2 * o2))
    tl.store(Outp + row, num / (na * nb + eps))


class ModelNew(nn.Module):
    def __init__(self, input_shape, output_size):
        super().__init__()
        self.sequential = nn.Sequential(
            nn.Linear(input_shape[1], 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, output_size),
        )
        self._K = int(input_shape[1])
        self._N = int(output_size)
        self._H1 = 256
        self._H2 = 128
        self._eps = 1e-08

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M = x1.shape[0]
        dev = x1.device
        dt = x1.dtype

        l0 = self.sequential[0]
        l2 = self.sequential[2]
        l4 = self.sequential[4]
        W0 = l0.weight.contiguous().to(dt)
        B0 = l0.bias.contiguous().to(dt)
        W2 = l2.weight.contiguous().to(dt)
        B2 = l2.bias.contiguous().to(dt)
        W4 = l4.weight.contiguous().to(dt)
        B4 = l4.bias.contiguous().to(dt)

        out = torch.empty((M,), dtype=dt, device=dev)
        grid = (M,)
        BN = 16  # pad N (<=10) up to a power of two
        _seq_cosine_kernel[grid](
            x1, x2, W0, B0, W2, B2, W4, B4, out,
            K=self._K, H1=self._H1, H2=self._H2, N=self._N,
            BK=64, BN=BN, eps=self._eps,
        )
        return out
