import torch
import triton
import triton.language as tl


@triton.jit
def _isin_tan_kernel(input_ptr, vocab_ptr, out_ptr,
                     input_len, vocab_len,
                     BLOCK_I: tl.constexpr, BLOCK_V: tl.constexpr):
    pid = tl.program_id(0)
    for start in range(pid, input_len, tl.num_programs(0)):
        idx = start + tl.arange(0, BLOCK_I)
        mask_i = idx < input_len
        x = tl.load(input_ptr + idx, mask=mask_i, other=0)
        found = tl.zeros([BLOCK_I], dtype=tl.int1)
        vstart = 0
        while vstart < vocab_len:
            vidx = vstart + tl.arange(0, BLOCK_V)
            mask_v = vidx < vocab_len
            v = tl.load(vocab_ptr + vidx, mask=mask_v, other=0)
            for k in tl.static_range(BLOCK_V):
                vval = tl.sum(tl.where(tl.arange(0, BLOCK_V) == k, v, 0))
                found = found | (x == vval)
            vstart += BLOCK_V
        result = found.to(tl.float32)
        tanv = tl.sin(result) / tl.cos(result)
        tl.store(out_ptr + idx, tanv, mask=mask_i)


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
        input_len = input_tensor.numel()
        vocab_len = vocab_tensor.numel()
        out = torch.empty_like(input_tensor, dtype=torch.float32)
        BLOCK_I = 32
        BLOCK_V = 8
        grid = (256,)
        _isin_tan_kernel[grid](
            input_tensor, vocab_tensor, out,
            input_len, vocab_len,
            BLOCK_I=BLOCK_I, BLOCK_V=BLOCK_V,
        )
        return out
