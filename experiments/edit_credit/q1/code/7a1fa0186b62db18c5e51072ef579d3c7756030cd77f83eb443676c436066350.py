import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_kernel(X1, X2,
                   WL1, BL1, WL2, BL2, WL3, BL3,
                   OUT,
                   N, P, Q, R):
    row = tl.program_id(0)
    aP = tl.arange(0, P)
    aQ = tl.arange(0, Q)
    aR = tl.arange(0, R)

    # ---- Layer1 (accumulate dot products via chunked row reduction) ----
    d11 = 0.0
    d12 = 0.0
    for b in range(0, N, 64):
        c = b + tl.arange(0, 64)
        xm = c < N
        v1 = tl.load(X1 + row * N + c, mask=xm, other=0.0).to(tl.float32)
        v2 = tl.load(X2 + row * N + c, mask=xm, other=0.0).to(tl.float32)
        wp = tl.load(WL1 + c[:, None] * P + aP[None, :], mask=xm[:, None], other=0.0).to(tl.float32)
        d11 += tl.sum(v1[:, None] * wp, axis=0)
        d12 += tl.sum(v2[:, None] * wp, axis=0)
    h11 = d11 + tl.load(BL1 + aP).to(tl.float32)
    h12 = d12 + tl.load(BL1 + aP).to(tl.float32)
    h11 = tl.maximum(h11, 0.0)
    h12 = tl.maximum(h12, 0.0)

    # ---- Layer2 ----
    d21 = 0.0
    d22 = 0.0
    for p in range(P):
        wq = tl.load(WL2 + p * Q + aQ).to(tl.float32)
        h11p = tl.sum(tl.where(aP == p, h11, 0.0))
        h12p = tl.sum(tl.where(aP == p, h12, 0.0))
        d21 += h11p * wq
        d22 += h12p * wq
    h21 = d21 + tl.load(BL2 + aQ).to(tl.float32)
    h22 = d22 + tl.load(BL2 + aQ).to(tl.float32)
    h21 = tl.maximum(h21, 0.0)
    h22 = tl.maximum(h22, 0.0)

    # ---- Layer3 ----
    o1 = 0.0
    o2 = 0.0
    for q in range(Q):
        wr = tl.load(WL3 + q * R + aR).to(tl.float32)
        h21q = tl.sum(tl.where(aQ == q, h21, 0.0))
        h22q = tl.sum(tl.where(aQ == q, h22, 0.0))
        o1 += h21q * wr
        o2 += h22q * wr
    o1 = o1 + tl.load(BL3 + aR).to(tl.float32)
    o2 = o2 + tl.load(BL3 + aR).to(tl.float32)

    # ---- cosine similarity over R ----
    dot = tl.sum(o1 * o2)
    n1 = tl.sqrt(tl.sum(o1 * o1))
    n2 = tl.sqrt(tl.sum(o2 * o2))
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

        out = torch.empty(M, dtype=dtype, device=dev)
        _cosine_kernel[(M,)](
            x1, x2,
            WL1, BL1, WL2, BL2, WL3, BL3,
            out,
            N, P, Q, R,
        )
        return out
