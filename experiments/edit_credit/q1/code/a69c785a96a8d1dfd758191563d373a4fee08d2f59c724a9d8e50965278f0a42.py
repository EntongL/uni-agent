import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_any_kernel(Xp, Ep, Outp,
                     L, K,
                     BL: tl.constexpr, BK: tl.constexpr):
    # Exact torch.isin + torch.any semantics over float data:
    # result = exists (l, k) such that X[l] == E[k]  (exact equality).
    # Single program; tile over the flattened X length L and over K.
    g = 0
    offs_k = tl.arange(0, BK)
    k_ok = offs_k < K
    for l0 in tl.range(0, L, BL):
        offs_l = l0 + tl.arange(0, BL)
        l_ok = offs_l < L
        xl = tl.load(Xp + offs_l, mask=l_ok, other=0.0)
        for k0 in tl.range(0, K, BK):
            ek = tl.load(Ep + k0 + offs_k, mask=k_ok, other=float('nan'))
            eq = (xl[:, None] == ek[None, :]).to(tl.int32)
            rowmax = tl.max(eq, 1)      # (BL,)
            anyhit = tl.max(rowmax, 0)  # scalar
            g = g | anyhit
    tl.store(Outp, g)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x, elements):
        x = x.contiguous()
        elements = elements.contiguous()
        L = x.numel()
        K = elements.numel()
        BL = 1024
        BK = min(1024, triton.next_power_of_2(max(K, 1)))
        slot = torch.empty(1, dtype=torch.int32, device=x.device)
        _isin_any_kernel[(1,)](x, elements, slot, L, K, BL=BL, BK=BK)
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
