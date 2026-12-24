import torch
import triton
import triton.language as tl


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
):
    pid = tl.program_id(0)
    x_offs = pid * BLOCK_X + tl.arange(0, BLOCK_X)
    x_mask = x_offs < n
    x = tl.load(x_ptr + x_offs * x_stride, mask=x_mask, other=0)

    # Accumulate a 0/1 float "is-in" mask (avoids a boolean intermediate).
    isin_f = tl.zeros([BLOCK_X], dtype=tl.float32)
    for i in range(0, m):
        v = tl.load(v_ptr + i * v_stride)
        isin_f += (x == v).to(tl.float32)
    # Membership is binary regardless of duplicates.
    isin_f = tl.minimum(isin_f, 1.0)

    # Reference computes tan on the 0/1 bool tensor in float32:
    #   tan(0) = 0, tan(1) = tan(1.0f).
    # Compute tan(1.0) in float32 in-kernel so it matches torch.tan exactly.
    one = tl.full([BLOCK_X], 1.0, dtype=tl.float32)
    tan_one = tl.tan(one)
    out = isin_f * tan_one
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
        )
        return out.view(input_tensor.shape)
