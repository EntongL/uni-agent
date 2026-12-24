import torch
import torch.nn as nn
import triton
import triton.language as tl


NEG_INF = float('-inf')


@triton.jit
def _probe_kernel(Xp, Ep, Outp,
                  M, N, K,
                  BM: tl.constexpr, BK: tl.constexpr):
    offs_m = tl.arange(0, BM)
    offs_k = tl.arange(0, BK)
    m_ok = offs_m < M
    k_ok = offs_k < K
    xb = tl.load(Xp + offs_m[:, None] * N + offs_k[None, :],
                 mask=m_ok[:, None], other=float('nan'))

    g = 0
    for k0 in tl.range(0, K, BK):
        ek = tl.load(Ep + k0 + offs_k, mask=k_ok, other=float('nan'))
        eq = (xb == ek[None, :]).to(tl.float32)
        one_minus = 1.0 - eq
        lq = tl.log2(one_minus)
        qlog = tl.sum(lq, 1)
        l2q = tl.log2(1.0 - tl.exp2(qlog))
        rlog = tl.sum(l2q, 0)
        if rlog > NEG_INF:
            g = 1

    tl.store(Outp, g)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x, elements):
        x = x.contiguous()
        elements = elements.contiguous()
        M, N = x.shape
        K = elements.shape[0]
        BM = triton.next_power_of_2(M)
        BK = triton.next_power_of_2(K)
        slot = torch.empty(1, dtype=torch.int32, device=x.device)
        _probe_kernel[(1,)](x, elements, slot, M, N, K, BM=BM, BK=BK)
        return slot.to(torch.bool).view(())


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
