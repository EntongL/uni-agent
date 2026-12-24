import math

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

    # tan is applied to the integer isin mask (0/1) cast to float64 by torch,
    # so the true values are tan(0.0)=0.0 and tan(1.0)=1.557407724654802.
    tan_one = tl.full((BLOCK,), 1.557407724654802, dtype=tl.float32)
    tan_zero = tl.zeros((BLOCK,), dtype=tl.float32)
    out = tl.where(found, tan_one, tan_zero)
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
