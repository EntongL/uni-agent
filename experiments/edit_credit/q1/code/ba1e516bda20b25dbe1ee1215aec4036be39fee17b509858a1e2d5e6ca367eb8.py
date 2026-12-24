import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_c3(X, Out, N, stride_c, stride_n, BLOCK_P: tl.constexpr):
    c = tl.program_id(0)
    p = tl.program_id(1)
    p0 = p * BLOCK_P
    offs_p = p0 + tl.arange(0, BLOCK_P)
    offs_c = tl.arange(0, 4)

    base = X + offs_c[:, None] * stride_c + offs_p[None, :] * stride_n
    m = (offs_c[:, None] == c) & (offs_p[None, :] < N)
    x = tl.load(base, mask=m, other=0.0)

    # tanh via stable form 2*sigmoid(2x)-1 = (1+e)/(1-e), e = exp(-2x)
    e = tl.exp(-2.0 * x)
    se = 1.0 + e
    t = (se - e) / se
    t = tl.where(m, t, 0.0)

    # exact torch-style softmax over the channel axis (C=3)
    mx = tl.max(t, 0)
    e2 = tl.exp(t - mx)
    s = tl.sum(e2, 0)
    inv_n = 1.0 / (N.to(tl.float32))
    r = (e2 / s) * inv_n
    r = tl.where(m, r, 0.0)

    obase = Out + offs_c[:, None] * stride_c + offs_p[None, :] * stride_n
    tl.store(obase, r, mask=m)


@triton.jit
def _tanh_softmax_c4(X, Out, N, stride_c, stride_n, BLOCK_P: tl.constexpr):
    c = tl.program_id(0)
    p = tl.program_id(1)
    p0 = p * BLOCK_P
    offs_p = p0 + tl.arange(0, BLOCK_P)
    offs_c = tl.arange(0, 4)

    base = X + offs_c[:, None] * stride_c + offs_p[None, :] * stride_n
    m = (offs_c[:, None] == c) & (offs_p[None, :] < N)
    x = tl.load(base, mask=m, other=0.0)

    e = tl.exp(-2.0 * x)
    se = 1.0 + e
    t = (se - e) / se
    t = tl.where(m, t, 0.0)

    mx = tl.max(t, 0)
    e2 = tl.exp(t - mx)
    s = tl.sum(e2, 0)
    inv_n = 1.0 / (N.to(tl.float32))
    r = (e2 / s) * inv_n
    r = tl.where(m, r, 0.0)

    obase = Out + offs_c[:, None] * stride_c + offs_p[None, :] * stride_n
    tl.store(obase, r, mask=m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        C = shape[1]
        N = 1
        for d in shape[2:]:
            N = N * d
        out = torch.empty_like(x)

        C_pow2 = triton.next_power_of_2(C)
        stride_c = C * N
        stride_n = 1

        max_p = 65535 // max(1, C_pow2)
        BLOCK_P = triton.next_power_of_2(max(1, (N + max_p - 1) // max_p))
        if BLOCK_P > N:
            BLOCK_P = max(1, triton.next_power_of_2(N))
        num_p = (N + BLOCK_P - 1) // BLOCK_P

        grid = (C_pow2, num_p)
        if C_pow2 == 4 and C == 3:
            _tanh_softmax_c3[grid](x, out, N, stride_c, stride_n, BLOCK_P)
        elif C_pow2 == 4 and C == 4:
            _tanh_softmax_c4[grid](x, out, N, stride_c, stride_n, BLOCK_P)
        else:
            raise NotImplementedError(f"unsupported channel count {C}")
        return out
