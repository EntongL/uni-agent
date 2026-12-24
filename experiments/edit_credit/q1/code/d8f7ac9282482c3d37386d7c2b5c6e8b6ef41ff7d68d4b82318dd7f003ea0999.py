import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmin_kernel(x_ptr, out_ptr, seq_len, features, BLOCK_SEQ: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    seq_off = col * BLOCK_SEQ + tl.arange(0, BLOCK_SEQ)
    feat_off = tl.arange(0, features)
    mask = seq_off < seq_len
    x = tl.load(x_ptr + row * seq_len * features + seq_off[:, None] * features + feat_off[None, :],
                mask=mask[:, None], other=float('inf'))
    m = tl.min(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    result = e / s
    tl.store(out_ptr + row * seq_len * features + seq_off[:, None] * features + feat_off[None, :],
             result, mask=mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        if self.dim == 1:
            batch, seq_len, features = x.shape
            BLOCK_SEQ = 32
            grid = (batch, triton.cdiv(seq_len, BLOCK_SEQ))
            _softmin_kernel[grid](x, out, seq_len, features, BLOCK_SEQ=BLOCK_SEQ)
        else:
            batch, seq_len, features = x.shape
            BLOCK_FEAT = 32
            grid = (batch * seq_len, triton.cdiv(features, BLOCK_FEAT))
            _softmin_kernel[grid](x, out, features, seq_len, BLOCK_SEQ=BLOCK_FEAT)
        return out
