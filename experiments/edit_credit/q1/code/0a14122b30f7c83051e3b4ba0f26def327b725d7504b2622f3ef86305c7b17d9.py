import torch
import torch.nn as nn
import triton
import triton.language as tl
import triton.language.extra.libdevice as libdevice


@triton.jit
def _tanh_sigmoid_kernel(X, Out, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    xf = tl.load(X + offs).to(tl.float32)

    # torch scalar tanh(x) == libdevice tanhf (single transcendental).
    # fp32-accumulating fp16 tensor op rounds the EXACT scalar tanh(x) to fp16,
    # so tf must equal libdevice tanhf bit-for-bit.
    tf = libdevice.tanh(xf)

    # fp16 round-trip: tanh(x) is stored as fp16 (storage) before sigmoid reads it.
    # sigmoid is monotone increasing, so its arg is <= x, i.e. <= 1.0 in fp16 range.
    tv = tf.to(tl.float16).to(tl.float32)

    # torch fp16 sigmoid == (float)expf(-tv) then 1/(1+e) then fp16 round,
    # where e=expf(-tv) equals fp16-rounded exp(-tv) because fp16 mantissa bits
    # are a subset of fp32 mantissa bits.
    e = libdevice.exp(-tv)
    s = (1.0 / (1.0 + e)).to(tl.float16)
    tl.store(Out + offs, s)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        total = x.numel()
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _tanh_sigmoid_kernel[grid](x, out, BLOCK_SIZE=BLOCK_SIZE)
        return out
