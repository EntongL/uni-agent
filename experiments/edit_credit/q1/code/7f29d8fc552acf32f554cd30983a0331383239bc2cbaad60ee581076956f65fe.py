import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x_ptr, weight_ptr, out_ptr, scratch_ptr, n_rows, emb_dim, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    if pid == 0:
        offs = tl.arange(0, BLOCK)
        mask = offs < n_rows
        x = tl.load(x_ptr + offs, mask=mask)
        tl.store(scratch_ptr + offs, tl.exp(x), mask=mask)
        tl.store(scratch_ptr + n_rows + tl.arange(0, 1), tl.full((1,), 1, tl.float32))
    else:
        row = pid - 1
        if row < n_rows:
            while tl.load(scratch_ptr + n_rows + tl.arange(0, 1)).max() == 0:
                pass
            idx = tl.load(scratch_ptr + row).to(tl.int64)
            cols = tl.arange(0, BLOCK)
            cmask = cols < emb_dim
            vals = tl.load(weight_ptr + idx * emb_dim + cols, mask=cmask)
            tl.store(out_ptr + row * emb_dim + cols, vals, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, exp_input_dim, emb_num_embeddings, emb_embedding_dim):
        super().__init__()
        self.emb_num_embeddings = emb_num_embeddings
        self.emb_embedding_dim = emb_embedding_dim
        self._weight = torch.randn(emb_num_embeddings, emb_embedding_dim)

    def forward(self, x):
        x = x.contiguous()
        weight = self._weight.to(x.device)
        n_rows = x.shape[0]
        out = torch.empty((n_rows, self.emb_embedding_dim), dtype=x.dtype, device=x.device)
        scratch = torch.zeros(n_rows + 1, dtype=torch.float32, device=x.device)
        _fused_kernel[(n_rows + 1,)](x, weight, out, scratch, n_rows, self.emb_embedding_dim, BLOCK=32)
        return out
