import torch
import triton
import triton.language as tl


@triton.jit
def _cosine_similarity_max_kernel(x_ptr, y_ptr, out_ptr,
                                  n_rows, dim, BLOCK_DIM: tl.constexpr):
    pid = tl.program_id(0)
    if pid >= n_rows:
        return
    offs = tl.arange(0, BLOCK_DIM)
    mask = offs < dim
    x = tl.load(x_ptr + pid * dim + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + pid * dim + offs, mask=mask, other=0.0)
    num = tl.sum(x * y, axis=0)
    den = tl.sqrt(tl.sum(x * x, axis=0) * tl.sum(y * y, axis=0))
    sim = num / (den + 1e-12)
    tl.store(out_ptr + pid, sim)


@triton.jit
def _max_kernel(in_ptr, out_ptr, n_rows, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    if pid == 0:
        offs = tl.arange(0, BLOCK)
        idx = 0
        acc = float('-inf')
        while idx < n_rows:
            mask = (idx + offs) < n_rows
            vals = tl.load(in_ptr + idx + offs, mask=mask, other=float('-inf'))
            acc = tl.maximum(acc, tl.max(vals, axis=0))
            idx += BLOCK
        tl.store(out_ptr, acc)


class ModelNew(torch.nn.Module):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        n_rows = x.shape[0]
        dim = x.shape[1]
        sim = torch.empty(n_rows, device=x.device, dtype=torch.float32)
        out = torch.empty(1, device=x.device, dtype=torch.float32)
        BLOCK_DIM = triton.next_power_of_2(dim)
        _cosine_similarity_max_kernel[(n_rows,)](
            x, y, sim, n_rows, dim, BLOCK_DIM=BLOCK_DIM)
        BLOCK = 256
        _max_kernel[(1,)](sim, out, n_rows, BLOCK=BLOCK)
        return out[0]
