import torch
import triton
import triton.language as tl


@triton.jit
def _triu_transpose_kernel(x_ptr, out_ptr,
                           batch_size, seq_len):
    b = tl.program_id(0)
    i = tl.program_id(1)
    j = tl.program_id(2)
    # output[i, b, j] = x[b, i, j] if i >= j else 0
    x_offset = (b * seq_len + i) * seq_len + j
    value = tl.load(x_ptr + x_offset)
    result = value if (i >= j) else 0
    # out shape (seq_len, batch_size, seq_len), index [i, b, j]
    out_offset = (i * batch_size + b) * seq_len + j
    tl.store(out_ptr + out_offset, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size: int):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        seq_len = x.size(1)
        out = torch.empty((seq_len, batch_size, seq_len), device=x.device, dtype=x.dtype)
        _triu_transpose_kernel[(batch_size, seq_len, seq_len)](x, out, batch_size, seq_len)
        return out
