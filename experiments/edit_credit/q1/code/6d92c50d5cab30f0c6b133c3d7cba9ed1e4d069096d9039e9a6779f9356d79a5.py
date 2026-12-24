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
    BLOCK: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    # Fixed grid of 256 programs; each loops over its assigned tiles of x.
    npid = tl.num_programs(0)
    ntiles = (n + BLOCK - 1) // BLOCK
    for tile in range(tl.program_id(0), ntiles, npid):
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask, other=0)

        found = tl.zeros([BLOCK], dtype=tl.int1)
        for v0 in range(0, m, BLOCK_V):
            v_offs = v0 + tl.arange(0, BLOCK_V)
            v_mask = v_offs < m
            v = tl.load(v_ptr + v_offs, mask=v_mask, other=0)
            eq = (x[:, None] == v[None, :]) & v_mask[None, :]
            hit = tl.max(tl.sum(eq, axis=1).to(tl.int1), axis=0)
            found = found | hit

        result = tl.where(found, 1.0, 0.0)
        out = libdevice.tan(result)
        tl.store(out_ptr + offs, out, mask=mask)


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
        BLOCK = 256
        BLOCK_V = 256
        grid = (256,)
        _isin_tan_kernel[grid](
            x,
            v,
            out,
            n,
            m,
            BLOCK=BLOCK,
            BLOCK_V=BLOCK_V,
        )
        return out.view(input_tensor.shape)
