import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_poly(x):
    # x in [0,1].  a = acos(x)  =>  cos(a)=x, a in [0, pi/2].
    # Half-angle, cancellation-free:  sin(a/2) = sqrt((1-x)/2)
    #   =>  a = 2 * asin( s ),  s = sqrt((1-x)/2) in [0, 0.7071], s2 <= 0.5.
    # asin(s) = s * (1 + sum_n C_n * s2^n),  C_n = (2n)!/(4^n (n!)^2 (2n+1)).
    half = tl.full((), 0.5, tl.float32)
    s2 = tl.maximum(half - half * x, 0.0)          # (1-x)/2, no catastrophic cancellation
    s = tl.sqrt(s2)
    # Horner evaluation of P(s2) = sum_{n=0..12} C_n * s2^n
    r = tl.full((), 0.006447210311889649, tl.float32)   # C12
    r = r * s2 + 0.007312525873598845                    # C11
    r = r * s2 + 0.008390335809616815                    # C10
    r = r * s2 + 0.009761609529194078                    # C9
    r = r * s2 + 0.011551800896139705                    # C8
    r = r * s2 + 0.01396484375                           # C7
    r = r * s2 + 0.017352764423076924                    # C6
    r = r * s2 + 0.022372159090909092                    # C5
    r = r * s2 + 0.030381944444444444                    # C4
    r = r * s2 + 0.044642857142857144                    # C3
    r = r * s2 + 0.075                                   # C2
    r = r * s2 + 0.16666666666666666                     # C1
    r = r * s2 + 1.0                                     # C0
    asin_s = s * r
    two = tl.full((), 2.0, tl.float32)
    return two * asin_s


@triton.jit
def _acos_triu_kernel(x_ptr, out_ptr, M, N,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    ptrs = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(ptrs, mask=mask, other=0.0)
    x = _acos_poly(x)

    triu_mask = offs_m[:, None] <= offs_n[None, :]
    out = tl.where(triu_mask, x, 0.0)

    tl.store(ptrs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.shape[-1]
        orig_shape = x.shape
        if x.dim() == 2:
            x2 = x
            out2 = out
        else:
            x2 = x.reshape(-1, N)
            out2 = out.reshape(-1, N)
        M2 = x2.shape[0]

        BLOCK_M = 64
        BLOCK_N = 64
        grid = (triton.cdiv(M2, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _acos_triu_kernel[grid](x2, out2, M2, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out2.view(orig_shape)
