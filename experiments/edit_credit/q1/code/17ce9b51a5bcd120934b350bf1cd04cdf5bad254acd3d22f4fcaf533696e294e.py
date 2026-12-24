import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_softmax_kernel(X, T1, OUT,
                        B, S, C,
                        BLOCK_S: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs_s = tl.arange(0, BLOCK_S)
    mask_s = offs_s < S

    # X[b, s, c] : stride over s is C
    x_ptrs = X + pid_b * S * C + offs_s * C + pid_c
    x = tl.load(x_ptrs, mask=mask_s, other=float('-inf'))

    # T1[s, c]
    t1_ptrs = T1 + offs_s * C + pid_c
    t1 = tl.load(t1_ptrs, mask=mask_s, other=float('-inf'))

    m = tl.minimum(x, t1)

    # softmax over s (1D)
    mmax = tl.max(m, 0)
    e = tl.exp(m - mmax)
    denom = tl.sum(e, 0)
    out = e / denom

    out_ptrs = OUT + pid_b * S * C + offs_s * C + pid_c
    tl.store(out_ptrs, out, mask=mask_s)


class ModelNew(nn.Module):
    def __init__(self, shape1, shape2):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(shape1))
        self.tensor2 = nn.Parameter(torch.randn(shape2))

    def forward(self, x):
        B, S, C = x.shape
        out = torch.empty_like(x)
        BLOCK_S = triton.next_power_of_2(S)
        grid = (B, C)
        _min_softmax_kernel[grid](x, self.tensor1, out, B, S, C,
                                  BLOCK_S=BLOCK_S)
        return out
