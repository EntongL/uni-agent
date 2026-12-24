import torch
import triton
import triton.language as tl


@triton.jit
def _cosine_similarity_max_kernel(x_ptr, y_ptr, sim_ptr, out_ptr,
                                  n_rows, dim,
                                  BLOCK_DIM: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    # Phase 1: grid-stride loop computing each row's cosine similarity.
    idx = pid
    while idx < n_rows:
        offs = tl.arange(0, BLOCK_DIM)
        mask = offs < dim
        x = tl.load(x_ptr + idx * dim + offs, mask=mask, other=0.0)
        y = tl.load(y_ptr + idx * dim + offs, mask=mask, other=0.0)
        num = tl.sum(x * y, axis=0)
        den = tl.sqrt(tl.sum(x * x, axis=0) * tl.sum(y * y, axis=0))
        sim = num / (den + 1e-12)
        tl.store(sim_ptr + idx, sim)
        idx += num_progs
    # Phase 2: grid-stride loop reducing the similarity vector to its max.
    acc = float('-inf')
    j = pid * BLOCK
    while j < n_rows:
        joffs = j + tl.arange(0, BLOCK)
        jmask = joffs < n_rows
        vals = tl.load(sim_ptr + joffs, mask=jmask, other=float('-inf'))
        acc = tl.maximum(acc, tl.max(vals, axis=0))
        j += num_progs * BLOCK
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
        BLOCK = 256
        grid = (256,)
        _cosine_similarity_max_kernel[grid](
            x, y, sim, out, n_rows, dim,
            BLOCK_DIM=BLOCK_DIM, BLOCK=BLOCK, num_warps=4)
        return out[0]
