import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_kernel(X1, X2,
                   WL1, BL1, WL2, BL2, WL3, BL3,
                   OUT,
                   N, P, Q, R,
                   aN, aP, aQ, aR):
    row = tl.program_id(0)
    bN = tl.arange(0, N)
    bP = tl.arange(0, P)
    bQ = tl.arange(0, Q)
    bR = tl.arange(0, triton.next_power_of_2(R))
    mR = bR < R

    # ---- Layer1 ----
    x1 = tl.load(X1 + row * N + bN).to(tl.float32)
    x2 = tl.load(X2 + row * N + bN).to(tl.float32)
    wp = tl.load(WL1 + bN * P + bP).to(tl.float32)
    h11 = tl.sum(x1 * wp, 0) + tl.load(BL1 + bP).to(tl.float32)
    h12 = tl.sum(x2 * wp, 0) + tl.load(BL1 + bP).to(tl.float32)
    h11 = tl.maximum(h11, 0.0)
    h12 = tl.maximum(h12, 0.0)

    # ---- Layer2 ----
    wq = tl.load(WL2 + bP * Q + bQ).to(tl.float32)
    h21 = tl.sum(h11 * wq, 0) + tl.load(BL2 + bQ).to(tl.float32)
    h22 = tl.sum(h12 * wq, 0) + tl.load(BL2 + bQ).to(tl.float32)
    h21 = tl.maximum(h21, 0.0)
    h22 = tl.maximum(h22, 0.0)

    # ---- Layer3 ----
    wr = tl.load(WL3 + bQ * R + bR, mask=mR[None, :], other=0.0).to(tl.float32)
    o1 = tl.sum(h21 * wr, 0) + tl.load(BL3 + bR, mask=mR, other=0.0).to(tl.float32)
    o2 = tl.sum(h22 * wr, 0) + tl.load(BL3 + bR, mask=mR, other=0.0).to(tl.float32)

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
            tl.arange(0, N), tl.arange(0, P), tl.arange(0, Q), tl.arange(0, triton.next_power_of_2(R)),
        )
        return out
