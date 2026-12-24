import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_self_kernel(X, OUT,
                      scale,
                      H,                       # attention head size D
                      BLOCK_D: tl.constexpr):
    # Each program handles one row i (one query).
    # For Q=K=V=X[i]:  s[j,k] = scale * X[i,j]*X[i,k]
    #                 V[j,k] = X[i,j]*X[i,k]
    # out[j] = sum_k softmax_k(s[j,:]) * V[j,k]
    #        = X[i,j] * sum_k softmax_k(s[j,:]) * X[i,k]
    row = tl.program_id(0)
    base = X + row * H
    offs_j = tl.arange(0, BLOCK_D)
    offs_k = tl.arange(0, BLOCK_D)

    # load full row: row[j] = X[i, j]  -> [BLOCK_D]
    rowv = tl.load(base + offs_j, mask=offs_j < H, other=0.0)

    # scores s[j,k] = scale * rowv[j] * rowv[k]
    s = scale * (rowv[:, None] * rowv[None, :])       # [BLOCK_D, BLOCK_D]
    s = tl.where(offs_k[None, :] < H, s, float("-inf"))

    m = tl.max(s, 1)                                   # [BLOCK_D]
    p = tl.exp(s - m[:, None])                          # [BLOCK_D, BLOCK_D]
    l = tl.sum(p, 1)                                   # [BLOCK_D]

    # V[j,k] = rowv[j]*rowv[k] ; accumulate sum_k p[j,k]*V[j,k]
    V = rowv[:, None] * rowv[None, :]                   # [BLOCK_D, BLOCK_D]
    acc = tl.sum(p * V, 1)                              # [BLOCK_D]

    out = acc / l                                       # [BLOCK_D]
    tl.store(OUT + row * H + offs_j, out, mask=offs_j < H)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        H = self.attention_head_size
        out = torch.empty_like(x)

        BLOCK_D = triton.next_power_of_2(H)

        _sdpa_self_kernel[(B,)](
            x, out,
            self.scaling_factor,
            H,
            BLOCK_D=BLOCK_D,
        )
        return out
