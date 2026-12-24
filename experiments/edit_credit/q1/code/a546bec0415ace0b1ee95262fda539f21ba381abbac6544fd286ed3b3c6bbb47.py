import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_any_kernel(
    X_ptr,
    E_ptr,
    OUT_ptr,
    R,
    N,
    K,
    RN,
    RB: tl.constexpr,
    NB: tl.constexpr,
    KB: tl.constexpr,
):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    r0 = pid0 * RB
    e0 = pid1 * KB
    r_offs = r0 + tl.arange(0, RB)
    e_offs = e0 + tl.arange(0, KB)
    row_m = r_offs < R
    e_m = e_offs < K
    e_v = tl.load(E_ptr + e_offs, mask=e_m, other=0.0)
    acc = tl.zeros((1,), dtype=tl.int1)
    for nb in range(0, (N + NB - 1) // NB):
        n_offs = nb * NB + tl.arange(0, NB)
        n_m = n_offs < N
        col_m = row_m[:, None] & n_m[None, :]
        xb = tl.load(X_ptr + r_offs[:, None] * N + n_offs[None, :], mask=col_m, other=0.0)
        eq = (xb[:, :, None] == e_v[None, None, :]).to(tl.int1)
        percol = tl.max(tl.max(eq, axis=2), axis=1)
        acc = acc | tl.max(percol)
    oidx = pid0 * R * N + pid1
    tl.store(OUT_ptr + oidx, acc)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.zeros(elements_shape, dtype=torch.float32))

    def forward(self, x, elements):
        x = x.contiguous()
        elements = elements.contiguous()
        if x.dim() == 1:
            x = x.reshape(1, x.numel())
        R, N = int(x.shape[0]), int(x.shape[1])
        K = int(elements.numel())
        RB, NB, KB = 16, 128, 64
        RBc = triton.cdiv(R, RB)
        KBc = triton.cdiv(K, KB)
        OUT = torch.empty(RBc * R * N * KBc, dtype=torch.int8, device=x.device)
        _isin_any_kernel[(RBc, KBc)](x, elements, OUT, R, N, K, R * N, RB=RB, NB=NB, KB=KB)
        return OUT.reshape(R * N, KBc).any().any()
