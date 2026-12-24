import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_gelu_bias_kernel(x_ptr, bias_ptr, out_ptr,
                           H, W,
                           BM: tl.constexpr, BN: tl.constexpr):
    # One program handles a contiguous 2D (H,W) matrix (flattened channel)
    # laid out at a fixed base offset. Grid dim0 indexes these matrices.
    pid = tl.program_id(0)

    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)

    base = pid * H * W
    offs_h = offs_m[:, None]
    offs_w = offs_n[None, :]

    x_ptrs = x_ptr + base + offs_h * W + offs_w
    x = tl.load(x_ptrs)
    # torch.triu over the last two dims: keep h <= w
    mask = (offs_h <= offs_w) & (offs_h < H) & (offs_w < W)
    x = tl.where(mask, x, 0.0)
    # GELU tanh approximation (matches nn.GELU(approximate='tanh') backend path):
    #   0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    c0 = 0.7978845608028654
    c1 = 0.044715
    inner = c0 * (x + c1 * x * x * x)
    e = tl.exp(2.0 * inner)
    tanh_val = 1.0 - 2.0 / (e + 1.0)
    gelu = 0.5 * x * (1.0 + tanh_val)
    # elementwise bias loaded from the pre-broadcast full-shape tensor
    b = tl.load(bias_ptr + base + offs_h * W + offs_w)
    res = gelu + b
    out_ptrs = out_ptr + base + offs_h * W + offs_w
    tl.store(out_ptrs, res)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, I, H, W = x.shape
        # Broadcast bias exactly as torch does: (I,1,1) -> (B,I,H,W) elementwise.
        # Reshape bias (I,1,1) to (1,I,1,1) so it aligns with (B,I,H,W) per channel.
        bias_full = self.bias.view(1, I, 1, 1).expand(B, I, H, W).contiguous()
        out = torch.empty_like(x)
        BM = 32
        BN = 32
        grid = (B * I * (H // BM) * (W // BN),)
        _triu_gelu_bias_kernel[grid](x, bias_full, out, H, W, BM=BM, BN=BN)
        return out
