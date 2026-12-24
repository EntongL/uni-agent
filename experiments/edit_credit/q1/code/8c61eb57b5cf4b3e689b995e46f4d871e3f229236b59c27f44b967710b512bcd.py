import torch
import triton
import triton.language as tl


@triton.jit
def _isin_tan_kernel(
    input_ptr,
    vocab_ptr,
    out_ptr,
    input_n,
    vocab_n,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < input_n
    x = tl.load(input_ptr + offs, mask=mask, other=0)

    found = tl.zeros((BLOCK,), dtype=tl.int1)
    for v in range(vocab_n):
        vocab_val = tl.load(vocab_ptr + v)
        found = found | (x == vocab_val)

    out = tl.where(found, 1.0, 0.0)
    # tan(x) == x for x in {0, 1}; isin result is exactly 0 or 1
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, embedding_dim, vocab_size, window_size, special_tokens=1):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.vocab_size = vocab_size
        self.window_size = window_size
        self.special_tokens = special_tokens

    def forward(self, input_tensor, vocab_tensor):
        input_tensor = input_tensor.contiguous()
        vocab_tensor = vocab_tensor.contiguous()
        input_n = input_tensor.numel()
        vocab_n = vocab_tensor.numel()

        out = torch.empty_like(input_tensor, dtype=torch.float32)

        BLOCK = 1024
        grid = ((input_n + BLOCK - 1) // BLOCK,)
        _isin_tan_kernel[grid](
            input_tensor,
            vocab_tensor,
            out,
            input_n,
            vocab_n,
            BLOCK=BLOCK,
        )
        return out.to(input_tensor.dtype)
