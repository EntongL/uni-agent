import torch
import triton
import triton.language as tl


@triton.jit
def _isin_tan_kernel(
    input_ptr,
    vocab_ptr,
    out_ptr,
    n_input,
    n_vocab,
    BLOCK_IN: tl.constexpr,
    BLOCK_VOCAB: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for start in range(pid * BLOCK_IN, n_input, num_programs * BLOCK_IN):
        in_offsets = start + tl.arange(0, BLOCK_IN)
        in_mask = in_offsets < n_input
        x = tl.load(input_ptr + in_offsets, mask=in_mask, other=0)

        # isin: x is present anywhere in vocab
        found = tl.zeros([BLOCK_IN], dtype=tl.int1)
        for v_start in range(0, n_vocab, BLOCK_VOCAB):
            v_offsets = v_start + tl.arange(0, BLOCK_VOCAB)
            v_mask = v_offsets < n_vocab
            v = tl.load(vocab_ptr + v_offsets, mask=v_mask, other=0)
            for i in tl.static_range(BLOCK_IN):
                xi = tl.sum(tl.where(in_offsets == start + i, x, 0))
                eq = xi == v
                found = found | (tl.sum(eq.to(tl.int1), axis=0) > 0)

        # tan of a boolean: tan(0)=0, tan(1)=tan(1.0)
        y = tl.where(found, 1.5574077246546920, 0.0)
        tl.store(out_ptr + in_offsets, y, mask=in_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, embedding_dim, vocab_size, window_size, special_tokens=1):
        super(ModelNew, self).__init__()
        self.embedding_dim = embedding_dim
        self.vocab_size = vocab_size
        self.window_size = window_size
        self.special_tokens = special_tokens

    def forward(self, input_tensor, vocab_tensor):
        x = input_tensor
        out = torch.empty_like(x, dtype=torch.float32)
        n_input = x.numel()
        n_vocab = vocab_tensor.numel()
        BLOCK_IN = 64
        BLOCK_VOCAB = 64
        grid = (256,)
        _isin_tan_kernel[grid](
            x,
            vocab_tensor,
            out,
            n_input,
            n_vocab,
            BLOCK_IN=BLOCK_IN,
            BLOCK_VOCAB=BLOCK_VOCAB,
        )
        return out
