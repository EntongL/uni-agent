import torch
import triton
import triton.language as tl


@triton.jit
def _isin_tan_kernel(input_ptr, vocab_ptr, out_ptr,
                     n_in, n_vocab,
                     BLOCK_IN: tl.constexpr, BLOCK_V: tl.constexpr):
    # tan(1) in float32; membership is only ever 0 or 1, and tan(0)=0.
    TAN_ONE: tl.constexpr = 1.5574077246548019

    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    # Load the (small) vocab values once into a register tile.
    v_idx = tl.arange(0, BLOCK_V)
    vocab = tl.load(vocab_ptr + v_idx, mask=v_idx < n_vocab, other=0)

    # Loop over input tiles across the fixed grid.
    for it in range(pid, tl.cdiv(n_in, BLOCK_IN), nprog):
        in_idx = it * BLOCK_IN + tl.arange(0, BLOCK_IN)
        in_mask = in_idx < n_in
        x = tl.load(input_ptr + in_idx, mask=in_mask, other=0)

        # isin: x is a member of vocab iff any vocab element equals x.
        eq = (x[:, None] == vocab[None, :])
        member = tl.max(eq.to(tl.int32), axis=1)  # 1 if member else 0

        # tan of the boolean membership: tan(0)=0, tan(1)=TAN_ONE.
        y = tl.where(member == 1, TAN_ONE, 0.0)
        tl.store(out_ptr + in_idx, y, mask=in_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, embedding_dim, vocab_size, window_size, special_tokens=1):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.vocab_size = vocab_size
        self.window_size = window_size
        self.special_tokens = special_tokens

    def forward(self, input_tensor, vocab_tensor):
        input_tensor = input_tensor.reshape(-1)
        vocab_tensor = vocab_tensor.reshape(-1)
        n_in = input_tensor.numel()
        n_vocab = vocab_tensor.numel()

        out = torch.empty_like(input_tensor)

        BLOCK_IN = 64
        BLOCK_V = triton.next_power_of_2(n_vocab)
        if BLOCK_V > 64:
            BLOCK_V = 64

        grid = (256,)
        _isin_tan_kernel[grid](
            input_tensor, vocab_tensor, out,
            n_in, n_vocab,
            BLOCK_IN=BLOCK_IN, BLOCK_V=BLOCK_V,
        )
        return out
