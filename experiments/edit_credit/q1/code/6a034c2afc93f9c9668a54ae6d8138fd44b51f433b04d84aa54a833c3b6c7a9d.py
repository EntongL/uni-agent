import torch
import triton
import triton.language as tl


# tan is applied to the boolean membership mask (values 0 or 1).
# tan(0.0) = 0.0, tan(1.0) = 1.5574077246549023.
_TAN_ONE = tl.constexpr(1.5574077246549023)


@triton.jit
def _isin_tan_kernel_v4(input_ptr, vocab_ptr, out_ptr,
                        n_in, n_vocab,
                        BLOCK_IN: tl.constexpr, BLOCK_V: tl.constexpr):
    pid = tl.program_id(0)
    in_start = pid * BLOCK_IN

    # Load the vocab values once (small set) into a register tile.
    v_mask = tl.arange(0, BLOCK_V) < n_vocab
    vocab = tl.load(vocab_ptr + tl.arange(0, BLOCK_V), mask=v_mask, other=0)

    for _ in range(0, tl.cdiv(n_in, BLOCK_IN)):
        in_idx = in_start + tl.arange(0, BLOCK_IN)
        in_mask = in_idx < n_in
        x = tl.load(input_ptr + in_idx, mask=in_mask, other=0)

        # isin: x is in vocab iff any vocab element equals x.
        eq = (x[:, None] == vocab[None, :])
        in_set = tl.max(eq.to(tl.int32), axis=1)  # 1 if member else 0

        # tan of the boolean membership value (0 or 1).
        y = tl.where(in_set == 1, _TAN_ONE.to(tl.float32), 0.0)
        tl.store(out_ptr + in_idx, y, mask=in_mask)
        in_start += BLOCK_IN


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
        BLOCK_V = max(triton.next_power_of_2(n_vocab), 1)

        grid = (triton.cdiv(n_in, BLOCK_IN),)
        _isin_tan_kernel_v4[grid](
            input_tensor, vocab_tensor, out,
            n_in, n_vocab,
            BLOCK_IN=BLOCK_IN, BLOCK_V=BLOCK_V,
        )
        return out
