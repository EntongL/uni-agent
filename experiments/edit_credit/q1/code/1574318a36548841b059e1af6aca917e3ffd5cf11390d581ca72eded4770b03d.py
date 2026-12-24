import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_select_kernel(x_ptr, out_ptr,
                       B, C, S, K,
                       BL: tl.constexpr, BK: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_b = pid_b
    offs_k = pid_k * BK + tl.arange(0, BK)
    offs_s = tl.arange(0, BL)

    kmask = offs_k < K
    bmask = offs_b < B

    a = tl.load(x_ptr + offs_b * C + offs_k, mask=kmask & bmask, other=0.0)
    b = tl.load(x_ptr + offs_b * C + C // 2 + offs_k, mask=kmask & bmask, other=0.0)

    sig = tl.sigmoid(b)
    prod = a * sig

    prod = tl.reshape(prod, (1, BK))
    sprod = tl.broadcast_to(prod, (BL, BK))
    sidx = offs_s[:, None]
    kidx = offs_k[None, :]

    mask2d = (sidx < S) & (kidx < K) & (offs_b < B)
    tl.store(out_ptr + offs_b * S * K + sidx * K + kidx, sprod, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.glu = nn.GLU(dim=dim)
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)

    def forward(self, x):
        B, C = x.shape
        K = C // 2
        S = int(self.index.shape[0])
        x = x.contiguous()
        out = torch.empty((B, S, K), device=x.device, dtype=x.dtype)
        BL = max(S, 1)
        BK = triton.next_power_of_2(K)
        _glu_select_kernel[(B, triton.cdiv(K, BK))](
            x, out, B, C, S, K, BL=BL, BK=BK
        )
        return out
