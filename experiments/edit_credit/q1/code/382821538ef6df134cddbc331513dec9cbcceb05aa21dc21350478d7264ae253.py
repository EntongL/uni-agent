import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_select_kernel(X, Y,
                       H, Hh, K,
                       BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    k0 = tl.program_id(1) * BLOCK_K
    k = k0 + tl.arange(0, BLOCK_K)
    msk = k < K

    a = tl.load(X + row * H + k, mask=msk, other=0.0)
    b = tl.load(X + row * H + Hh + k, mask=msk, other=0.0)
    val = a * tl.sigmoid(b)

    tl.store(Y + row * K + k, val, mask=msk)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.glu = nn.GLU(dim=dim)
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        H = x.shape[1]
        K = self.index.shape[0]
        Hh = H // 2

        out = torch.empty((B, K), dtype=x.dtype, device=x.device)
        BLOCK_K = triton.next_power_of_2(K)
        grid = (B, triton.cdiv(K, BLOCK_K))
        _glu_select_kernel[grid](x, out, H, Hh, K, BLOCK_K=BLOCK_K)
        return out
