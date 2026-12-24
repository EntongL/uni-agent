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
    offset = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offset < input_n

    x = tl.load(input_ptr + offset, mask=mask, other=0)

    found = tl.zeros([BLOCK], dtype=tl.int1)
    for v in range(0, vocab_n):
        vocab_val = tl.load(vocab_ptr + v)
        found = found | (x == vocab_val)

    # torch.tan on a boolean tensor casts to float32: tan(0)=0, tan(1)=tan(1)
    f = found.to(tl.float32)
    y = tl.math.tan(f)
    tl.store(out_ptr + offset, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, embedding_dim, vocab_size, window_size, special_tokens=1):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.vocab_size = vocab_size
        self.window_size = window_size
        self.special_tokens = special_tokens

    def forward(self, input_tensor, vocab_tensor):
        input_n = input_tensor.numel()
        vocab_n = vocab_tensor.numel()
        out = torch.empty_like(input_tensor)

        in_flat = input_tensor.reshape(-1)
        vocab_flat = vocab_tensor.reshape(-1)
        out_flat = out.reshape(-1)

        BLOCK = 256
        grid = (triton.cdiv(input_n, BLOCK),)
        _isin_tan_kernel[grid](
            in_flat,
            vocab_flat,
            out_flat,
            input_n,
            vocab_n,
            BLOCK=BLOCK,
        )
        return out
