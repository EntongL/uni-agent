import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_fmod_kernel(Xp, Bp, Op,
                          M, N,
                          BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    x_ptrs = Xp + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(x_ptrs, mask=mask2d, other=0.0)

    # Softplus beta=1, threshold=20, half=False. Match torch log1p(exp(x)) closely.
    ex_neg = tl.exp(-tl.maximum(x, 0.0))      # exp(-x) when x>0 else 1 ; <=1 no overflow
    pos_branch = tl.maximum(x, 0.0) + tl.log(ex_neg + 1.0)
    ex_safe = tl.exp(tl.minimum(x, 0.0))       # exp(x) when x<0 else 1 ; <=1 no overflow
    neg_branch = tl.log(ex_safe + 1.0)
    sp_uncl = tl.where(x > 0.0, pos_branch, neg_branch)
    threshold = 20.0
    sp = tl.where(x > threshold, x, sp_uncl)

    # bias broadcast over N
    b = tl.load(Bp + offs_n, mask=mask_n, other=0.0)
    b2d = tl.broadcast_to(b[None, :], (BLOCK_M, BLOCK_N))

    # torch.fmod == C fmod == truncation toward zero of quotient, sign of dividend.
    # n = trunc(sp / b);  out = sp - n * b
    qb = sp / b2d
    n = tl.where(qb >= 0.0, tl.floor(qb), tl.ceil(qb))   # trunc toward zero
    out = sp - n * b2d

    o_ptrs = Op + offs_m[:, None] * N + offs_n[None, :]
    tl.store(o_ptrs, out, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.softplus = nn.Softplus()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty_like(x)
        BLOCK_M = 64
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _softplus_fmod_kernel[grid](x, self.bias, out, M, N,
                                    BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
