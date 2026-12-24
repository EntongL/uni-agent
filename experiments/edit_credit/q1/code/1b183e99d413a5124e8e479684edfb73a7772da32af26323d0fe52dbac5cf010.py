import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_kernel(X1, X2,
                   WL1, BL1, WL2, BL2, WL3, BL3,
                   OUT,
                   N, P, Q, R,
                   BLOCK_N: tl.constexpr, BLOCK_P: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_R: tl.constexpr):
    row = tl.program_id(0)

    offs_n = tl.arange(0, BLOCK_N)
    offs_p = tl.arange(0, BLOCK_P)
    offs_q = tl.arange(0, BLOCK_Q)
    offs_r = tl.arange(0, BLOCK_R)

    mN = offs_n < N
    mP = offs_p < P
    mQ = offs_q < Q
    mR = offs_r < R

    x1 = tl.load(X1 + row * N + offs_n, mask=mN, other=0.0).to(tl.float32)
    x2 = tl.load(X2 + row * N + offs_n, mask=mN, other=0.0).to(tl.float32)

    # Layer1: W1[n,p]
    w11 = tl.load(WL1 + offs_n[:, None] * P + offs_p[None, :], mask=mN[:, None] & mP[None, :], other=0.0).to(tl.float32)
    w12 = tl.load(WL1 + offs_n[:, None] * P + offs_p[None, :], mask=mN[:, None] & mP[None, :], other=0.0).to(tl.float32)
    h11 = tl.sum(x1[:, None] * w11, 0) + tl.load(BL1 + offs_p, mask=mP, other=0.0)
    h11 = tl.maximum(h11, 0.0)
    h12 = tl.sum(x2[:, None] * w12, 0) + tl.load(BL1 + offs_p, mask=mP, other=0.0)
    h12 = tl.maximum(h12, 0.0)

    # Layer2: W2[p,q]
    w21 = tl.load(WL2 + offs_p[:, None] * Q + offs_q[None, :], mask=mP[:, None] & mQ[None, :], other=0.0).to(tl.float32)
    w22 = tl.load(WL2 + offs_p[:, None] * Q + offs_q[None, :], mask=mP[:, None] & mQ[None, :], other=0.0).to(tl.float32)
    h21 = tl.sum(h11[:, None] * w21, 0) + tl.load(BL2 + offs_q, mask=mQ, other=0.0)
    h21 = tl.maximum(h21, 0.0)
    h22 = tl.sum(h12[:, None] * w22, 0) + tl.load(BL2 + offs_q, mask=mQ, other=0.0)
    h22 = tl.maximum(h22, 0.0)

    # Layer3: W3[q,r]
    w31 = tl.load(WL3 + offs_q[:, None] * R + offs_r[None, :], mask=mQ[:, None] & mR[None, :], other=0.0).to(tl.float32)
    w32 = tl.load(WL3 + offs_q[:, None] * R + offs_r[None, :], mask=mQ[:, None] & mR[None, :], other=0.0).to(tl.float32)
    o1 = tl.sum(h21[:, None] * w31, 0) + tl.load(BL3 + offs_r, mask=mR, other=0.0)
    o2 = tl.sum(h22[:, None] * w32, 0) + tl.load(BL3 + offs_r, mask=mR, other=0.0)

    dot = tl.sum(o1 * o2)
    n1 = tl.sqrt(tl.sum(o1 * o1))
    n2 = tl.sqrt(tl.sum(o2 * o2))
    denom = tl.maximum(n1 * n2, 1e-12)
    val = dot / denom
    tl.store(OUT + row, val)


class ModelNew(nn.Module):
    def __init__(self, input_shape, output_size):
        super().__init__()
        self.sequential = nn.Sequential(
            nn.Linear(input_shape[1], 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, output_size)
        )

    def forward(self, x1, x2):
        M, N = x1.shape
        lins = [m for m in self.sequential if isinstance(m, nn.Linear)]
        l1, l2, l3 = lins
        P = l1.out_features
        Q = l2.out_features
        R = l3.out_features

        dev = x1.device
        dtype = x1.dtype
        WL1 = l1.weight.to(dtype).contiguous()
        BL1 = l1.bias.to(dtype).contiguous()
        WL2 = l2.weight.to(dtype).contiguous()
        BL2 = l2.bias.to(dtype).contiguous()
        WL3 = l3.weight.to(dtype).contiguous()
        BL3 = l3.bias.to(dtype).contiguous()

        out = torch.empty(M, dtype=dtype, device=dev)
        _cosine_kernel[(M,)](
            x1, x2,
            WL1, BL1, WL2, BL2, WL3, BL3,
            out,
            N, P, Q, R,
            BLOCK_N=triton.next_power_of_2(N),
            BLOCK_P=triton.next_power_of_2(P),
            BLOCK_Q=triton.next_power_of_2(Q),
            BLOCK_R=triton.next_power_of_2(R),
        )
        return out
