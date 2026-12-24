import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_logical_and_kernel(
    X_ptr, E_ptr, OUT_ptr,
    M, N, Elen,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_E: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = rm < M
    mask_n = rn < N
    off2 = rm[:, None] * N + rn[None, :]
    m2 = mask_m[:, None] & mask_n[None, :]

    x = tl.load(X_ptr + off2, mask=m2, other=0.0)
    one = x == 1.0

    res = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int1)
    for e0 in tl.range(0, Elen, BLOCK_E):
        re = e0 + tl.arange(0, BLOCK_E)
        evalid = re < Elen
        ev = tl.load(E_ptr + re, mask=evalid, other=1e30)
        hit = (x[:, :, None] == ev[None, None, :])
        hit = tl.max(tl.where(evalid[None, None, :], hit, 0), 2).to(tl.int1)
        res = res | hit

    tl.store(OUT_ptr + off2, res & one, mask=m2)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))
        self._M = int(input_shape[0])
        self._N = int(input_shape[1])
        self._E = int(elements_shape[0])

    def forward(self, x):
        x = x.contiguous()
        E = self.elements.contiguous()
        M, N = self._M, self._N
        El = self._E
        out = torch.empty_like(x)

        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_E = 64

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _isin_logical_and_kernel[grid](
            x, E, out, M, N, El,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_E=BLOCK_E,
        )
        return out
