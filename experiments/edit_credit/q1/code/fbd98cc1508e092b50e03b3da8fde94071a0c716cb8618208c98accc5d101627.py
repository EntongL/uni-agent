import torch
import triton
import triton.language as tl


@triton.jit
def _isin_tan_kernel(input_ptr, vocab_ptr, out_ptr,
                     n_input, n_vocab,
                     BLOCK_IN: tl.constexpr, BLOCK_V: tl.constexpr):
    pid = tl.program_id(0)
    in_off = pid * BLOCK_IN + tl.arange(0, BLOCK_IN)
    in_mask = in_off < n_input
    in_vals = tl.load(input_ptr + in_off, mask=in_mask, other=0)

    isin = tl.zeros([BLOCK_IN], dtype=tl.int1)
    for v0 in range(0, n_vocab, BLOCK_V):
        v_off = v0 + tl.arange(0, BLOCK_V)
        v_mask = v_off < n_vocab
        v_vals = tl.load(vocab_ptr + v_off, mask=v_mask, other=0)
        match = (in_vals[:, None] == v_vals[None, :])
        isin = isin | tl.max(match.to(tl.int1), axis=1)

    # isin result is 0 or 1; tan(0)=0, tan(1)=1.5574077246548019
    tan_val = tl.where(isin, 1.5574077246548019, 0.0)
    tl.store(out_ptr + in_off, tan_val, mask=in_mask)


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
        n_input = input_tensor.numel()
        n_vocab = vocab_tensor.numel()
        out = torch.empty(input_tensor.shape, dtype=torch.float32,
                          device=input_tensor.device)

        BLOCK_IN = 32
        BLOCK_V = 32
        grid = (triton.cdiv(n_input, BLOCK_IN),)
        _isin_tan_kernel[grid](
            input_tensor, vocab_tensor, out,
            n_input, n_vocab,
            BLOCK_IN=BLOCK_IN, BLOCK_V=BLOCK_V,
        )
        return out
