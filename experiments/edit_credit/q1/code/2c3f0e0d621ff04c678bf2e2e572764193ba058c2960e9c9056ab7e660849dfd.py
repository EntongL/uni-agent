import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_fmod_2d_kernel(
    X_ptr, B_ptr, OUT_ptr,
    M, N,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    x_ptrs = X_ptr + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(x_ptrs, mask=mask, other=0.0)
    b = tl.load(B_ptr + offs_n, mask=mask_n, other=1.0)

    # Softplus with beta=1, threshold=20 (matches nn.Softplus()).
    # log1p(exp(x)) ~ log(1 + exp(x)); randn inputs are O(1) so no cancellation.
    ex = tl.exp(tl.where(x > 20.0, 0.0, x))
    sp = tl.where(x > 20.0, x, tl.log(1.0 + ex))

    # torch.fmod(x, y) = x - trunc(x/y)*y
    r = sp / b
    tr = tl.where(r >= 0, tl.floor(r), tl.ceil(r))
    out = sp - tr * b

    out_ptrs = OUT_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.softplus = nn.Softplus()
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.input_size = input_size
        self.bias_shape = bias_shape

    def forward(self, x):
        x2 = x.contiguous()
        out = torch.empty_like(x2)
        M, N = x2.shape
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_M = 1
        grid = (M, triton.cdiv(N, BLOCK_N))
        _softplus_fmod_2d_kernel[grid](
            x2, self.bias, out, M, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
