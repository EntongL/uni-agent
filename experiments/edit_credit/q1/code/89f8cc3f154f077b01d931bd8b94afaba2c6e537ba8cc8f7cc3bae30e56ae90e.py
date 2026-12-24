import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _scalar_any_gelu_kernel(x_ptr, bias_ptr, out_ptr, n,
                            BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = x_ptr + pid * n
    s = tl.zeros((), dtype=tl.float32)
    for off in range(0, n, BLOCK):
        s += tl.sum(tl.load(base + off))
    y = s + tl.load(bias_ptr)
    y = y * 0.5 * (1.0 + tl.erf(y * 0.7071067811865476))
    tl.store(out_ptr + pid, y)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.register_buffer("bias", torch.randn(bias))

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty((x.shape[0], 1), dtype=x.dtype, device=x.device)
        _scalar_any_gelu_kernel[(x.shape[0],)](x, self.bias, out, n, BLOCK=1024)
        return out
