import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _attn_fp32_kernel(
    x_ptr, o_ptr,
    H,
    scaling_factor,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    # single program; M == H == head size, fully materialised fp32 attention
    offs = tl.arange(0, BLOCK_H)
    # load x as [M, H]
    x_ptrs = x_ptr + offs[:, None] * H + offs[None, :]
    x = tl.load(x_ptrs)
    xT = tl.trans(x)
    # scores = x @ x^T  (elementwise multiply-reduce, fp32)
    scores = tl.sum(x[:, :, None] * x[None, :, :], axis=1)
    scores = scores * scaling_factor
    # softmax over columns
    mx = tl.max(scores, axis=1)
    e = tl.exp(scores - mx[:, None])
    s = tl.sum(e, axis=1)
    p = e / s[:, None]
    # out = p @ x
    out = tl.sum(p[:, :, None] * x[None, :, :], axis=1)
    tl.store(o_ptr + offs[:, None] * H + offs[None, :], out)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        H = x.shape[-1]
        o = torch.empty_like(x)
        _attn_fp32_kernel[(1,)](x, o, H, self.scaling_factor,
                                BLOCK_M=H, BLOCK_H=H)
        return o
