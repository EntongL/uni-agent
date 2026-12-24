import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(
    x1_ptr, x2_ptr, w0_ptr, w1_ptr, bias_ptr, out_ptr,
    N, M, OF,
    BLOCK_N: tl.constexpr,
):
    # Each program handles one output row (n) and all out_features.
    n = tl.program_id(0)
    if n < N:
        i = n // M
        j = n % M
        v1 = tl.load(x1_ptr + i)
        v2 = tl.load(x2_ptr + j)

        offs_o = tl.arange(0, BLOCK_N)
        mask_o = offs_o < OF
        w0 = tl.load(w0_ptr + offs_o, mask=mask_o, other=0.0)
        w1 = tl.load(w1_ptr + offs_o, mask=mask_o, other=0.0)
        bias = tl.load(bias_ptr + offs_o, mask=mask_o, other=0.0)
        acc = v1 * w0 + v2 * w1 + bias

        tl.store(out_ptr + n * OF + offs_o, acc, mask=mask_o)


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
        OF = self.out_features
        w0 = self.w0.to(x1.dtype)
        w1 = self.w1.to(x1.dtype)
        bias = self.bias.to(x1.dtype)
        out = torch.empty(N, OF, dtype=x1.dtype, device=x1.device)
        BLOCK_N = triton.next_power_of_2(OF)
        grid = (N,)
        _linear_kernel[grid](
            x1, x2, w0, w1, bias, out,
            N, M, OF,
            BLOCK_N=BLOCK_N,
        )
        return out
