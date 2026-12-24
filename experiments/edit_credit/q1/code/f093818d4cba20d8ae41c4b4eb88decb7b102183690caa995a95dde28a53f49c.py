import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _fused_row_kernel(
    X, W1, B1, W2, B2, H, OUT,
    M, K1,
    N1: tl.constexpr, N2: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(0)

    # ---- layer 1: h[row, :] = softplus(x[row,:] @ W1^T + B1) / 2.0 ----
    offs_n1 = tl.arange(0, N1)
    offs_k1 = tl.arange(0, BK)
    x_ptrs = X + row * K1 + offs_k1
    w1_ptrs = W1 + offs_n1[:, None] * K1 + offs_k1[None, :]
    acc1 = tl.zeros((N1,), dtype=tl.float32)
    for _ in range(0, K1, BK):
        xv = tl.load(x_ptrs)
        w1v = tl.load(w1_ptrs)
        acc1 += tl.sum(w1v * xv[None, :], 1)
        x_ptrs += BK
        w1_ptrs += BK
    b1v = tl.load(B1 + offs_n1)
    acc1 = acc1 + b1v
    sp = tl.log(1.0 + tl.exp(-tl.abs(acc1))) + tl.maximum(acc1, 0.0)
    sp = sp * 0.5
    h_ptrs = H + row * N1 + offs_n1
    tl.store(h_ptrs, sp.to(H.dtype.element_ty))

    # ---- layer 2: out[row, :] = h[row,:] @ W2^T + B2 (h[row] ready in this program) ----
    offs_n2 = tl.arange(0, N2)
    offs_k2 = tl.arange(0, BK)
    h_ptrs2 = H + row * N1 + offs_k2
    w2_ptrs = W2 + offs_n2[:, None] * N1 + offs_k2[None, :]
    acc2 = tl.zeros((N2,), dtype=tl.float32)
    for _ in range(0, N1, BK):
        hv = tl.load(h_ptrs2)
        w2v = tl.load(w2_ptrs)
        acc2 += tl.sum(w2v * hv[None, :], 1)
        h_ptrs2 += BK
        w2_ptrs += BK
    b2v = tl.load(B2 + offs_n2)
    acc2 = acc2 + b2v
    out_ptrs = OUT + row * N2 + offs_n2
    tl.store(out_ptrs, acc2.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K1 = self.input_size
        N1 = self.hidden_size
        N2 = self.output_size

        w1 = self.fc1.weight  # (N1, K1)
        b1 = self.fc1.bias    # (N1,)
        w2 = self.fc2.weight  # (N2, N1)
        b2 = self.fc2.bias    # (N2,)

        h = torch.empty((M, N1), device=x.device, dtype=x.dtype)
        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        BK = 32
        grid = (M,)
        _fused_row_kernel[grid](x, w1, b1, w2, b2, h, out,
                                M, K1, N1, N2, BK=BK)

        return out
