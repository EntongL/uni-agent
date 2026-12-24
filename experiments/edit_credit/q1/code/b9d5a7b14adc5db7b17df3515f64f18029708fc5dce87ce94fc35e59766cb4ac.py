import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, OUT, max_value, log_base, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    m = tl.maximum(x, max_value)
    res = tl.log2(m / log_base)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, max_value, log_base):
        super().__init__()
        self.input_size = input_size
        self.max_value = max_value
        self.log_base = log_base

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        x_flat = x.reshape(-1)
        out_flat = out.reshape(-1)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _max_log2_kernel[grid](x_flat, out_flat, self.max_value, self.log_base, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out


if __name__ == "__main__":
    input_size = (16, 3, 256, 256)
    max_value = 10.0
    log_base = 2.0
    torch.manual_seed(0)
    x = torch.randn(input_size)
    ref = Model(input_size, max_value, log_base)(x)
    got = ModelNew(input_size, max_value, log_base)(x)
    print("max abs err:", (ref - got).abs().max().item())
    print("allclose:", torch.allclose(ref, got))
