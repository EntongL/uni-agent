import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_any_kernel(Xp, Ep, Op,
                     M, N, K,
                     BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    base = pid_m * BLOCK_M
    offs_m = base + tl.arange(0, BLOCK_M)
    m_ok = offs_m < M
    xv = tl.load(Xp + offs_m[:, None] * N + tl.arange(0, BLOCK_K)[None, :],
                 mask=m_ok[:, None], other=float('nan'))

    anymatch = tl.zeros((), dtype=tl.int1)
    for k0 in tl.range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_ok = offs_k < K
        ev = tl.load(Ep + offs_k, mask=k_ok, other=float('nan'))
        eq = xv == ev[None, :]
        hit = tl.max(tl.max(tl.where(eq, 1, 0), 1), 0)
        anymatch = anymatch | (hit != 0)

    outmask = base < M
    tl.store(Op + pid_m, anymatch, mask=outmask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x, elements):
        x = x.contiguous()
        elements = elements.contiguous()
        M, N = x.shape
        K = elements.shape[0]

        BM = 32
        BM_pow = triton.next_power_of_2(BM)
        BK_pow = triton.next_power_of_2(K)
        nprog = (M + BM - 1) // BM

        out = torch.empty(nprog, dtype=torch.int32, device=x.device)

        _isin_any_kernel[(nprog,)](
            x, elements, out, M, N, K,
            BLOCK_M=BM_pow, BLOCK_K=BK_pow,
        )

        return torch.any(out.to(torch.bool))


def get_inputs():
    batch_size = 64
    input_shape = (batch_size, 128)
    elements_shape = (128,)
    x = torch.randn(input_shape)
    elements = torch.randn(elements_shape)
    return [x, elements]


def get_init_inputs():
    batch_size = 64
    input_shape = (batch_size, 128)
    elements_shape = (128,)
    return [input_shape, elements_shape]
