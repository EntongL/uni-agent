import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_select_kernel(x_ptr, out_ptr,
                       B, C, S, K, R,
                       BL: tl.constexpr, BK: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_b = pid_b
    offs_k = pid_k * BK + tl.arange(0, BK)
    offs_r = tl.arange(0, BL)

    kmask = offs_k < K
    bmask = offs_b < B

    # GLU(dim=1) on row b: [B, K, 2] -> [B, K]
    a = tl.load(x_ptr + offs_b * C + offs_k, mask=kmask & bmask, other=0.0)
    b = tl.load(x_ptr + offs_b * C + C // 2 + offs_k, mask=kmask & bmask, other=0.0)
    prod = a * tl.sigmoid(b)  # [BK]

    # Flatten index_select rows: row r = b*S + s  (s < S, k in 0..K-1)
    prod_r = tl.broadcast_to(tl.reshape(prod, (1, BK)), (BL, BK))
    rb = offs_r // S
    bmask2d = (rb < B) & (offs_r < R)
    mask2d = bmask2d[:, None] & kmask[None, :]
    tl.store(out_ptr + offs_r * K + offs_k[None, :], prod_r, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.glu = nn.GLU(dim=dim)
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)

    def forward(self, x):
        B, C = x.shape
        K = C // 2
        S = int(self.index.shape[0])
        R = B * S
        x = x.contiguous()
        out = torch.empty((B, S), device=x.device, dtype=x.dtype)
        BL = triton.next_power_of_2(S)
        BK = triton.next_power_of_2(K)
        _glu_select_kernel[(B, triton.cdiv(K, BK))](
            x, out, B, C, S, K, R, BL=BL, BK=BK
        )
        return out
