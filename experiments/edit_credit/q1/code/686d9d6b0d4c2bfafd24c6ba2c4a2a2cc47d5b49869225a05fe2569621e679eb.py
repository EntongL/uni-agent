import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_gelu_bias_kernel(x_ptr, bias_ptr, out_ptr,
                           I, H, W,
                           BM: tl.constexpr, BN: tl.constexpr):
    # pid0 = channel i (input_size), pid1 = row block over H, pid2 = col block over W
    pid_i = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    # 2D tile over (H, W) for one channel
    offs_h = offs_m[:, None]
    offs_w = offs_n[None, :]

    x_ptrs = x_ptr + pid_i * H * W + offs_h * W + offs_w
    x = tl.load(x_ptrs)
    mask = (offs_h <= offs_w) & (offs_h < H) & (offs_w < W)
    x = tl.where(mask, x, 0.0)
    # GELU tanh approximation
    h = x * 0.7978845608028654
    gelu = 0.5 * x * (1.0 + tl.tanh(h * (0.7978845608028654 + 0.044715 * x * x)))
    bias = tl.load(bias_ptr + pid_i * H * W)
    res = gelu + bias
    out_ptrs = out_ptr + pid_i * H * W + offs_h * W + offs_w
    tl.store(out_ptrs, res)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, I, H, W = x.shape
        out = torch.empty_like(x)
        BM = 32
        BN = 32
        grid = (I, triton.cdiv(H, BM), triton.cdiv(W, BN))
        _triu_gelu_bias_kernel[grid](x, self.bias, out, I, H, W, BM=BM, BN=BN)
        return out
