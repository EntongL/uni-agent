import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_softmax_kernel(
    x_ptr, w_ptr, out_ptr,
    M, N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    offs_m = row * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    w = tl.load(w_ptr + offs_n, mask=mask_n, other=0.0)

    # PReLU per-channel: weight per column (feature dim = N)
    prelu = tl.where(x > 0, x, w[None, :] * x)

    # softmax along dim=1 (columns)
    row_max = tl.max(prelu, axis=1)
    e = tl.exp(prelu - row_max[:, None])
    denom = tl.sum(e, axis=1)
    out = e / denom[:, None]

    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, num_parameters, dim):
        super().__init__()
        self.in_features = in_features
        self.num_parameters = num_parameters
        self.dim = dim
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=0.25)

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_M = 16
        BLOCK_N = triton.next_power_of_2(N)
        grid = (triton.cdiv(M, BLOCK_M),)
        _prelu_softmax_kernel[grid](
            x, self.prelu.weight, out,
            M, N,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
        )
        return out
