import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(x_ptr, out_ptr, HEIGHT: tl.constexpr, WIDTH: tl.constexpr):
    b = tl.program_id(0)
    h = tl.arange(0, HEIGHT)
    acc = tl.full((HEIGHT,), 1.0, dtype=tl.float32)
    for w0 in range(0, WIDTH, 1):
        idx = h * WIDTH + w0
        vals = tl.load(x_ptr + b * HEIGHT * WIDTH + idx)
        ex = tl.exp(vals)
        esp = 1.0 + ex
        esp_inv = 1.0 / esp
        tanh_sp = (esp - esp_inv) / (esp + esp_inv)
        mish = vals * tanh_sp
        acc = acc * mish
    tl.store(out_ptr + b * HEIGHT + h, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        height = x.shape[2]
        width = x.shape[3]
        out = torch.empty((batch_size, 1, height), dtype=x.dtype, device=x.device)
        _mish_prod_kernel[(batch_size,)](x, out, height, width)
        return out
