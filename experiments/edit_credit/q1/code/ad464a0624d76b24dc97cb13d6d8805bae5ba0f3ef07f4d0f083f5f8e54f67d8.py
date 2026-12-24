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
    anyrow = tl.zeros((N,), dtype=tl.int1)
    for rb in range(0, RB):
        row_m2 = (r0 + rb) < R
        n_offs = tl.arange(0, NB)
        xb = tl.load(X_ptr + (r0 + rb) * N + n_offs, mask=row_m2 & (n_offs < N), other=0.0)
        hitcol = tl.max((xb[None, :, None] == e_v[None, None, :]).to(tl.int1), axis=1)
        anyrow = anyrow | hitcol
    tl.store(OUT_ptr + pid0 * R * N + pid1 * N + tl.arange(0, N), anyrow.to(tl.int1))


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
        _isin_any_kernel[(RBc, KBc)](x, elements, OUT, R, N, K, RB=RB, NB=NB, KB=KB)
        return OUT.reshape(RBc, R, N, KBc).any().any()
