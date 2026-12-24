import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _constant_pad1d_kernel(
    x_ptr, out_ptr,
    seq_len, out_len,
    pad_left, value,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK
    offs = col + tl.arange(0, BLOCK)
    mask = offs < out_len
    src = offs - pad_left
    src_mask = (src >= 0) & (src < seq_len)
    vals = tl.load(x_ptr + row * seq_len + src, mask=src_mask, other=value)
    tl.store(out_ptr + row * out_len + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, value=0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.value = value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = x.shape
        out_len = seq_len + self.pad_left + self.pad_right
        out = torch.empty((batch_size, out_len), dtype=x.dtype, device=x.device)
        BLOCK = 32
        grid = (batch_size, (out_len + BLOCK - 1) // BLOCK)
        _constant_pad1d_kernel[grid](
            x, out, seq_len, out_len,
            self.pad_left, self.value,
            BLOCK=BLOCK,
        )
        return torch.detach(out)
