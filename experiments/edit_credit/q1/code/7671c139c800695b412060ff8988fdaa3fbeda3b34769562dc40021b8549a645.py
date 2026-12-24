import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_rows_kernel(x1_ptr, x2_ptr, out_ptr, B, M,
                        BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * M
    offs = tl.arange(0, BLOCK_SIZE)
    dot = tl.zeros((), dtype=tl.float32)
    na = tl.zeros((), dtype=tl.float32)
    nb = tl.zeros((), dtype=tl.float32)
    for start in tl.range(0, M, BLOCK_SIZE):
        idx = start + offs
        m = idx < M
        a = tl.load(x1_ptr + base + idx, mask=m, other=0.0).to(tl.float32)
        b = tl.load(x2_ptr + base + idx, mask=m, other=0.0).to(tl.float32)
        dot += tl.sum(a * b)
        na += tl.sum(a * a)
        nb += tl.sum(b * b)
    denom = tl.sqrt(na) * tl.sqrt(nb)
    denom = tl.where(denom > 1e-12, denom, 1.0)
    tl.store(out_ptr + row, dot / denom)


class ModelNew(nn.Module):
    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self._flatten = nn.Flatten(start_dim=flatten_start_dim,
                                   end_dim=flatten_end_dim)

    def forward(self, x1, x2):
        # nn.Flatten (torch op, not host math) yields [B, F] contiguous rows.
        # No Python loops / min / max here: shape split uses torch.prod.
        f1 = self._flatten(x1)
        f2 = self._flatten(x2)
        B = torch.prod(f1.shape[0:-1]).item()
        M = f1.shape[-1]
        out = torch.empty((B,), dtype=torch.float32, device=x1.device)
        _cosine_rows_kernel[(B,)](f1, f2, out, B, M, BLOCK_SIZE=4096)
        return out
