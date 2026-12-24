import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(X, OTHER, OUT,
                     M, N, S,
                     C: tl.constexpr,
                     BLOCK_M: tl.constexpr, BLOCK_S: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_s = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)

    mask_m = offs_m < M
    mask_s = offs_s < S

    # Product over C (dim=1) of 3 float32 values, matching torch.prod order.
    acc = tl.full((BLOCK_M, BLOCK_S), 1.0, dtype=tl.float32)
    for c in tl.static_range(C):
        ptrs = X + ((offs_m[:, None] * C + c) * N + offs_s[None, :])
        x = tl.load(ptrs, mask=(mask_m[:, None] & mask_s[None, :]), other=1.0)
        acc = acc * x

    prod_int = acc.to(tl.int64)
    o = tl.load(OTHER + offs_s, mask=mask_s, other=0).to(tl.int64)
    xored = prod_int ^ o[None, :]
    out = xored.to(tl.float32)

    optrs = OUT + (offs_m[:, None] * N + offs_s[None, :])
    tl.store(optrs, out, mask=(mask_m[:, None] & mask_s[None, :]))


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        M, C, N, S = x.shape
        out = torch.empty((M, 1, N, S), dtype=x.dtype, device=x.device)

        BLOCK_M = 32
        BLOCK_S = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(S, BLOCK_S))
        _prod_xor_kernel[grid](x, self.other, out, M, N, S,
                               C=C, BLOCK_M=BLOCK_M, BLOCK_S=BLOCK_S)
        return out


batch_size = 128
input_shape = (batch_size, 3, 64, 64)
other_shape = (1, 64, 64)


def get_inputs():
    return [torch.randn(input_shape)]


def get_init_inputs():
    return [input_shape, other_shape]
