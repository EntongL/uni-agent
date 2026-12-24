import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_kernel(X1, X2,
                   WL1, BL1, WL2, BL2, WL3, BL3,
                   OUT,
                   N, P, Q, R,
                   BP: tl.constexpr,
                   BQ: tl.constexpr,
                   BR: tl.constexpr):
    row = tl.program_id(0)
    aP = tl.arange(0, BP)
    aQ = tl.arange(0, BQ)
    aR = tl.arange(0, BR)

    # ---- Layer1 : row vector dot each output column (per-element scalar, no tl.dot) ----
    h11 = tl.zeros((BP,), tl.float32)
    h12 = tl.zeros((BP,), tl.float32)
    for n in range(N):
        x1v = tl.load(X1 + row * N + n).to(tl.float32)
        x2v = tl.load(X2 + row * N + n).to(tl.float32)
        w11 = tl.load(WL1 + n * P + aP).to(tl.float32)
        w12 = tl.load(WL1 + n * P + aP).to(tl.float32)
        h11 += x1v * w11
        h12 += x2v * w12
    h11 = h11 + tl.load(BL1 + aP).to(tl.float32)
    h12 = h12 + tl.load(BL1 + aP).to(tl.float32)
    h11 = tl.maximum(h11, 0.0)
    h12 = tl.maximum(h12, 0.0)

    # ---- Layer2 : h11 dot each next column ----
    h21 = tl.zeros((BQ,), tl.float32)
    h22 = tl.zeros((BQ,), tl.float32)
    for p in range(P):
        h11p = tl.sum(tl.where(aP == p, h11, 0.0))
        h12p = tl.sum(tl.where(aP == p, h12, 0.0))
        w21 = tl.load(WL2 + p * Q + aQ).to(tl.float32)
        w22 = tl.load(WL2 + p * Q + aQ).to(tl.float32)
        h21 += h11p * w21
        h22 += h12p * w22
    h21 = h21 + tl.load(BL2 + aQ).to(tl.float32)
    h22 = h22 + tl.load(BL2 + aQ).to(tl.float32)
    h21 = tl.maximum(h21, 0.0)
    h22 = tl.maximum(h22, 0.0)

    # ---- Layer3 : masked tiny scalar reduction ----
    o1 = tl.zeros((BR,), tl.float32)
    o2 = tl.zeros((BR,), tl.float32)
    for q in range(Q):
        h21q = tl.sum(tl.where(aQ == q, h21, 0.0))
        h22q = tl.sum(tl.where(aQ == q, h22, 0.0))
        w31 = tl.load(WL3 + q * R + aR, mask=aR < R, other=0.0).to(tl.float32)
        w32 = tl.load(WL3 + q * R + aR, mask=aR < R, other=0.0).to(tl.float32)
        o1 += h21q * w31
        o2 += h22q * w32
    o1 = o1 + tl.load(BL3 + aR, mask=aR < R, other=0.0).to(tl.float32)
    o2 = o2 + tl.load(BL3 + aR, mask=aR < R, other=0.0).to(tl.float32)

    # ---- cosine similarity over R ----
    om = tl.where(aR < R, o1, 0.0)
    on = tl.where(aR < R, o2, 0.0)
    dot = tl.sum(om * on)
    n1 = tl.sqrt(tl.sum(om * om))
    n2 = tl.sqrt(tl.sum(on * on))
    denom = tl.maximum(n1 * n2, 1e-12)
    tl.store(OUT + row, (dot / denom).to(OUT.dtype.element_ty))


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

        BP = triton.next_power_of_2(P)
        BQ = triton.next_power_of_2(Q)
        BR = triton.next_power_of_2(R)

        out = torch.empty(M, dtype=dtype, device=dev)
        _cosine_kernel[(M,)](
            x1, x2,
            WL1, BL1, WL2, BL2, WL3, BL3,
            out,
            N, P, Q, R,
            BP, BQ, BR,
        )
        return out
