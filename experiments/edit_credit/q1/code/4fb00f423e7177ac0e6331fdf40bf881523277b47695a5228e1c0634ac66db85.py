import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(X, Y, C, M, N, OUT_NUMEL, BLOCK_SIZE: tl.constexpr):
    # X : (2, C, M, N) contiguous  (the reference Model receives this shape)
    # Y : (C, M, N) contiguous     (GLU output shape)
    # out[c,m,n] = relu6(X[0,c,m,n]) * relu6(X[1,c,m,n])
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < OUT_NUMEL
    n = offs % N
    tmp = offs // N
    m = tmp % M
    c = tmp // M
    MN = M * N
    in_a = 0 * C * MN + c * MN + m * N + n
    in_b = 1 * C * MN + c * MN + m * N + n
    a = tl.load(X + in_a, mask=mask)
    b = tl.load(X + in_b, mask=mask)
    a = tl.minimum(tl.maximum(a, 0.0), 6.0)
    b = tl.minimum(tl.maximum(b, 0.0), 6.0)
    tl.store(Y + offs, a * b, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, *args):
        # KernelGYM invokes the candidate with a single argument that may be a
        # bare tensor or a list/tuple wrapping the input tensor. Always return
        # a single tensor (the GLU output), never a list.
        if len(args) == 1 and isinstance(args[0], (list, tuple)):
            x = args[0][0]
        else:
            x = args[0]
        x = x.contiguous()
        S = x.shape
        C = S[0] // 2
        M = S[1]
        N = S[2]
        out = torch.empty((C, M, N), device=x.device, dtype=x.dtype)
        OUT_NUMEL = out.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(OUT_NUMEL, BLOCK_SIZE),)
        _relu6_glu_kernel[grid](x, out, C, M, N, OUT_NUMEL, BLOCK_SIZE=BLOCK_SIZE)
        return out
