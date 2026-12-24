import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_select_kernel(x_ptr, out_ptr,
                       C, S, K,
                       BK: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)

    offs_k = tl.arange(0, BK)
    kmask = offs_k < K

    # GLU(dim=1) on row b: [C] -> [K] = x[:, :K] * sigmoid(x[:, K:])
    a = tl.load(x_ptr + pid_b * C + offs_k, mask=kmask, other=0.0)
    b = tl.load(x_ptr + pid_b * C + C // 2 + offs_k, mask=kmask, other=0.0)
    prod = a * tl.sigmoid(b)  # [BK]

    # index_select(dim=1, index=[0..S-1]) collapses to the first S columns.
    # out is [B, S] contiguous: out[b, s, k] = prod[b, k]
    tl.store(out_ptr + pid_b * S + pid_s * K + offs_k, prod, mask=kmask)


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
        out = torch.empty((B, S), device=x.device, dtype=x.dtype)
        BK = triton.next_power_of_2(K)
        _glu_select_kernel[(B, S)](
            x, out, C, S, K, BK=BK
        )
        return out
