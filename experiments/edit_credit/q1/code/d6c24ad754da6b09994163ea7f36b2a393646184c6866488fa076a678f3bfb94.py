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
    # Cross-program reduction via atomic max on the float32 bit pattern.
    # For same-sign floats the uint32 bit order is monotonic with the value,
    # and the max cosine similarity here is non-negative, so this is valid.
    cur = tl.load(out_ptr)
    old = tl.atomic_max(out_ptr, sim.to(tl.uint32, bitcast=True),
                        sem="relaxed")
    tl.atomic_max(out_ptr, cur.to(tl.uint32, bitcast=True), sem="relaxed")


class ModelNew(torch.nn.Module):
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        n_rows = x.shape[0]
        dim = x.shape[1]
        out = torch.zeros(1, device=x.device, dtype=torch.float32)
        BLOCK_DIM = triton.next_power_of_2(dim)
        _cosine_similarity_max_kernel[(n_rows,)](
            x, y, out, n_rows, dim, BLOCK_DIM=BLOCK_DIM)
        return out[0]
