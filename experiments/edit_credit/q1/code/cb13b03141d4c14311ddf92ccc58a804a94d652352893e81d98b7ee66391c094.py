import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmin_kernel(x_ptr, out_ptr, seq_len, FEATURES: tl.constexpr, BLOCK_SEQ: tl.constexpr):
    row = tl.program_id(0)
    seq_off = tl.arange(0, BLOCK_SEQ)
    feat_off = tl.arange(0, FEATURES)
    mask = seq_off < seq_len
    x = tl.load(x_ptr + row * seq_len * FEATURES + seq_off[:, None] * FEATURES + feat_off[None, :],
                mask=mask[:, None], other=float('-inf'))
    m = tl.max(x, axis=0)
    e = tl.exp(m - x)
    s = tl.sum(e, axis=0)
    result = e / s
    tl.store(out_ptr + row * seq_len * FEATURES + seq_off[:, None] * FEATURES + feat_off[None, :],
             result, mask=mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        batch, seq_len, features = x.shape
        BLOCK_SEQ = triton.next_power_of_2(seq_len)
        grid = (batch,)
        _softmin_kernel[grid](x, out, seq_len, FEATURES=features, BLOCK_SEQ=BLOCK_SEQ)
        return out
