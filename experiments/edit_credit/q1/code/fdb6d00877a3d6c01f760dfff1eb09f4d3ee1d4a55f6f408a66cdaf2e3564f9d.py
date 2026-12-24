import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _isin_tan_kernel(
    x_ptr,
    v_ptr,
    out_ptr,
    n,
    m,
    BLOCK_X: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    pid = tl.program_id(0)
    x_offs = pid * BLOCK_X + tl.arange(0, BLOCK_X)
    x_mask = x_offs < n
    x = tl.load(x_ptr + x_offs, mask=x_mask, other=0)

    found = tl.zeros([BLOCK_X], dtype=tl.int32)
    for v0 in range(0, m, BLOCK_V):
        v_offs = v0 + tl.arange(0, BLOCK_V)
        v_mask = v_offs < m
        v = tl.load(v_ptr + v_offs, mask=v_mask, other=0)
        eq = (x[:, None] == v[None, :]) & v_mask[None, :]
        eq = eq.to(tl.int32)
        cnt = tl.sum(eq, axis=1)
        hit = (cnt > 0).to(tl.int32)
        found = found | hit

    result = tl.where(found > 0, 1.0, 0.0)
    out = libdevice.tan(result)
    tl.store(out_ptr + x_offs, out, mask=x_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, embedding_dim, vocab_size, window_size, special_tokens=1):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.vocab_size = vocab_size
        self.window_size = window_size
        self.special_tokens = special_tokens

    def forward(self, input_tensor, vocab_tensor):
        x = input_tensor.contiguous()
        v = vocab_tensor.contiguous()
        n = x.numel()
        m = v.numel()
        out = torch.empty_like(x)
        BLOCK_X = 256
        BLOCK_V = 256
        grid = (triton.cdiv(n, BLOCK_X),)
        _isin_tan_kernel[grid](
            x,
            v,
            out,
            n,
            m,
            BLOCK_X=BLOCK_X,
            BLOCK_V=BLOCK_V,
        )
        return out.view(input_tensor.shape)
