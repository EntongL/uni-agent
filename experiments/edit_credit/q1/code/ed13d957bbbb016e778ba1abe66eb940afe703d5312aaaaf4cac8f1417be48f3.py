import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_any_kernel(Xp, Ep, Outp,
                     M, N, K,
                     BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    base = pid_m * BLOCK_M

    anymatch = tl.zeros((), dtype=tl.int1)

    for k0 in range(0, K, BLOCK_K):
        offs_m = base + tl.arange(0, BLOCK_M)
        offs_k = k0 + tl.arange(0, BLOCK_K)
        xmask = (offs_m < M) & (offs_k < N)
        emask = offs_k < K
        xv = tl.load(Xp + offs_m[:, None] * N + offs_k[None, :], mask=xmask[:, None], other=float('nan'))
        ev = tl.load(Ep + offs_k, mask=emask, other=float('nan'))
        eq = xv == ev[None, :]
        hit = tl.max(tl.max(tl.where(eq, 1, 0), 1), 0)
        anymatch = anymatch | (hit != 0)

    outmask = base < M
    tl.store(Outp + pid_m, anymatch, mask=outmask)


@triton.jit
def _any_reduce_kernel(Op, Finalp,
                       MPAD, BLOCK_M: tl.constexpr):
    offs_m = tl.arange(0, BLOCK_M)
    mask = offs_m < MPAD
    v = tl.load(Op + offs_m, mask=mask, other=0)
    r = tl.max(v, 0)
    tl.store(Finalp, r)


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
        BK = min(64, triton.next_power_of_2(max(1, K)))
        BM_pow = triton.next_power_of_2(BM)
        nprog = (M + BM - 1) // BM
        mpad = nprog * BM_pow

        out_partial = torch.empty(mpad, dtype=torch.int32, device=x.device)
        out_final = torch.empty(1, dtype=torch.int32, device=x.device)

        _isin_any_kernel[(nprog,)](
            x, elements, out_partial, M, N, K,
            BLOCK_M=BM_pow, BLOCK_K=BK,
        )
        _any_reduce_kernel[(1,)](
            out_partial, out_final, mpad,
            BLOCK_M=triton.next_power_of_2(mpad),
        )
        res_bool = (out_final[0].item() != 0)
        return torch.tensor(res_bool, device=x.device)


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
