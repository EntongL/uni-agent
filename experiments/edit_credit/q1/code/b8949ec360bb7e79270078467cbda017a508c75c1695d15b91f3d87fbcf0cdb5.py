import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(
    x1_ptr, x2_ptr, w0_ptr, w1_ptr, bias_ptr, out_ptr,
    N, M,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    i = offs_n // M
    j = offs_n % M

    v1 = tl.load(x1_ptr + i, mask=mask_n, other=0.0)
    v2 = tl.load(x2_ptr + j, mask=mask_n, other=0.0)

    offs_o = tl.arange(0, BLOCK_N)
    w0 = tl.load(w0_ptr + offs_o, mask=mask_n, other=0.0)
    w1 = tl.load(w1_ptr + offs_o, mask=mask_n, other=0.0)

    acc = v1 * w0 + v2 * w1
    bias = tl.load(bias_ptr + offs_o, mask=mask_n, other=0.0)
    acc = acc + bias

    tl.store(out_ptr + offs_n, acc, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_bool):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias_bool = bias_bool
        self.w0 = nn.Parameter(torch.zeros(out_features))
        self.w1 = nn.Parameter(torch.zeros(out_features))
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x1, x2):
        M = x2.shape[0]
        N = x1.shape[0] * M
        w0 = self.w0.to(x1.dtype)
        w1 = self.w1.to(x1.dtype)
        bias = self.bias.to(x1.dtype)
        out = torch.empty(N, dtype=x1.dtype, device=x1.device)
        BLOCK_N = 128
        grid = (triton.cdiv(N, BLOCK_N),)
        _linear_kernel[grid](
            x1, x2, w0, w1, bias, out,
            N, M,
            BLOCK_N=BLOCK_N,
        )
        return out.flatten()
