import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_and_kernel(X, ELT, OUT,
                     M, N, NE,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_E: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    x_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :], mask=x_mask, other=0.0)

    x_eq_1 = (x == 1.0)

    # Accumulate isin over chunks of elements
    isin_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    offs_e_base = tl.arange(0, BLOCK_E)
    for e_start in range(0, NE, BLOCK_E):
        offs_e = e_start + offs_e_base
        e_mask = offs_e < NE
        elt = tl.load(ELT + offs_e, mask=e_mask, other=float('inf'))
        eq = (x[:, :, None] == elt[None, None, :])
        chunk_hit = tl.max(eq.to(tl.int32), axis=2)
        isin_acc += chunk_hit

    isin = isin_acc > 0
    result = x_eq_1 & isin

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, result, mask=x_mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x):
        M, N = x.shape
        NE = self.elements.shape[0]

        out = torch.empty((M, N), dtype=torch.bool, device=x.device)

        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_E = 16

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _isin_and_kernel[grid](x, self.elements, out, M, N, NE,
                               BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_E=BLOCK_E)
        return out
