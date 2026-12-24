import torch
import triton
import triton.language as tl

# tan(1.0) in float32; tan(0.0) == 0.0. isin produces only 0/1 values.
_TAN_ONE = 1.557407724654902


@triton.jit
def _isin_tan_kernel(
    x_ptr,
    v_ptr,
    out_ptr,
    n,
    m,
    x_stride,
    v_stride,
    BLOCK_X: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    pid = tl.program_id(0)
    x_start = pid * BLOCK_X
    x_offs = x_start + tl.arange(0, BLOCK_X)
    x_mask = x_offs < n
    x = tl.load(x_ptr + x_offs * x_stride, mask=x_mask, other=0)

    isin = tl.zeros([BLOCK_X], dtype=tl.int1)
    for v0 in range(0, m, BLOCK_V):
        v_offs = v0 + tl.arange(0, BLOCK_V)
        v_mask = v_offs < m
        v = tl.load(v_ptr + v_offs * v_stride, mask=v_mask, other=0)
        eq = (x[:, None] == v[None, :]) & v_mask[None, :]
        hit = tl.max(tl.sum(eq, axis=1).to(tl.int1), axis=0)
        isin = isin | hit

    out = tl.where(isin, 1.557407724654902, 0.0)
    tl.store(out_ptr + x_offs * x_stride, out, mask=x_mask)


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
            1,
            1,
            BLOCK_X=BLOCK_X,
            BLOCK_V=BLOCK_V,
        )
        return out.view(input_tensor.shape)
