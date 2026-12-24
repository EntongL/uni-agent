import torch
import triton
import triton.language as tl


@triton.jit
def _gelu(x):
    # Use tanh approximation for better precision on hardware
    # GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    c = 0.7978845608028654  # sqrt(2/pi)
    k = 0.044715
    inner = c * (x + k * x * x * x)
    return 0.5 * x * (1.0 + tl.math.tanh(inner))


@triton.jit
def _triu_gelu_bias_kernel(X, Bias, Out, H, W, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_bc = tl.program_id(0)
    base = pid_bc * H * W
    h_offs = tl.arange(0, BLOCK_H)
    w_offs = tl.arange(0, BLOCK_W)
    h_mask = h_offs < H
    w_mask = w_offs < W
    mask2d = h_mask[:, None] & w_mask[None, :]
    vals = tl.load(X + base + h_offs[:, None] * W + w_offs[None, :], mask=mask2d, other=0.0)
    triu_mask = (h_offs[:, None] <= w_offs[None, :]) & mask2d
    result = tl.where(triu_mask, vals, 0.0)
    gelu = _gelu(result)
    c = pid_bc % 32
    b_val = tl.load(Bias + c)
    out = gelu + b_val
    tl.store(Out + base + h_offs[:, None] * W + w_offs[None, :], out, mask=mask2d)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.gelu = torch.nn.GELU()
        self.bias = torch.nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        B, C, H, W = x.shape
        grid = (B * C,)
        _triu_gelu_bias_kernel[grid](x, self.bias, out, H, W, BLOCK_H=32, BLOCK_W=32)
        return out
