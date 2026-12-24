import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_softmax_kernel(X, T1, OUT,
                        B, S, C,
                        BLOCK_S: tl.constexpr, BLOCK_C: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs_s = tl.arange(0, BLOCK_S)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)

    mask_c = offs_c < C
    mask = mask_c[None, :]

    # X[b, s, c]
    x_ptrs = X + pid_b * S * C + offs_s[:, None] * C + offs_c[None, :]
    x = tl.load(x_ptrs, mask=mask, other=0.0)

    # T1[s, c] broadcast over batch
    t1_ptrs = T1 + offs_s[:, None] * C + offs_c[None, :]
    t1 = tl.load(t1_ptrs, mask=mask, other=0.0)

    m = tl.minimum(x, t1)

    # softmax over dim=1 (s)
    mmax = tl.max(m, 0)
    e = tl.exp(m - mmax[None, :])
    denom = tl.sum(e, 0)
    out = e / denom[None, :]

    out_ptrs = OUT + pid_b * S * C + offs_s[:, None] * C + offs_c[None, :]
    tl.store(out_ptrs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shape1, shape2):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(shape1))
        self.tensor2 = nn.Parameter(torch.randn(shape2))

    def forward(self, x):
        B, S, C = x.shape
        out = torch.empty_like(x)
        BLOCK_S = triton.next_power_of_2(S)
        BLOCK_C = triton.next_power_of_2(C)
        grid = (B, triton.cdiv(C, BLOCK_C))
        _min_softmax_kernel[grid](x, self.tensor1, out, B, S, C,
                                  BLOCK_S=BLOCK_S, BLOCK_C=BLOCK_C)
        return out
