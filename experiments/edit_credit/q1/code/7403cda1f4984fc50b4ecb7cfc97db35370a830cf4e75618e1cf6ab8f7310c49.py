import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(x_ptr, out_ptr, height, width):
    b = tl.program_id(0)
    h = tl.arange(0, height)
    # accumulate product over width for each height lane
    # load column-wise in chunks to keep registers bounded
    acc = tl.full((height,), 1.0, dtype=tl.float32)
    for w0 in range(0, width, 1):
        w = w0 + tl.arange(0, 1)
        idx = h[:, None] * width + w[None, :]
        vals = tl.load(x_ptr + b * height * width + idx)
        ex = tl.exp(vals)
        esp = 1.0 + ex
        esp_inv = 1.0 / esp
        tanh_sp = (esp - esp_inv) / (esp + esp_inv)
        mish = vals * tanh_sp
        acc = acc * tl.max(mish, axis=1)
    tl.store(out_ptr + b * height + h, acc)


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
