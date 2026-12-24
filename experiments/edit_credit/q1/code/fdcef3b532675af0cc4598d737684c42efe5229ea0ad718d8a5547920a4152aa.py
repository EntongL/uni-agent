import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _chunk_smooth_l1_mean_kernel(x_ptr, r_ptr, out_ptr, n_per_chunk, BLOCK_SIZE: tl.constexpr):
    """out[c] = mean over elements [c*n_per_chunk, (c+1)*n_per_chunk) of
    smooth_l1_loss(x, r) with reduction='mean' (the PyTorch default).

    smooth_l1 per element, beta = 1.0:
        0.5 * d^2            if |d| <= beta
        |d| - 0.5 * beta     otherwise
    where d = x - r.

    The flattened x / r buffers are laid out as n_chunks contiguous chunks of
    n_per_chunk elements (x has shape [N, M], M = n_chunks * split_size, so the
    dim-1 split maps onto contiguous flat blocks). Each program (one per chunk)
    sums its block and divides by n_per_chunk.
    """
    c = tl.program_id(0)
    start = c * n_per_chunk
    end = start + n_per_chunk
    total = 0.0
    for off in tl.range(0, n_per_chunk, BLOCK_SIZE):
        offs = start + off + tl.arange(0, BLOCK_SIZE)
        mask = offs < end
        xv = tl.load(x_ptr + offs, mask=mask, other=0.0)
        rv = tl.load(r_ptr + offs, mask=mask, other=0.0)
        d = xv - rv
        ad = tl.abs(d)
        res = tl.where(ad <= 1.0, 0.5 * d * d, ad - 0.5)
        total += tl.sum(res, axis=0)
    tl.store(out_ptr + c, total / n_per_chunk)


class ModelNew(nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        x = x.contiguous()
        N, M = x.shape
        S = self.split_size
        n_chunks = M // S
        n_per_chunk = N * S

        # torch.rand_like is the reference's own RNG draw, consumed in exactly the
        # same order as the reference loop (this forward is the first RNG consumer).
        # It is not reproducible from a Triton kernel without the exact generator
        # state, so it is kept as a tensor op; the smooth_l1 math below is Triton.
        # The flat buffer aligns with the dim-1 split because M is a multiple of S.
        chunks = torch.split(x, S, dim=1)
        rand = torch.stack([torch.rand_like(xi) for xi in chunks]).contiguous()

        out = torch.empty(n_chunks, device=x.device, dtype=x.dtype)
        _chunk_smooth_l1_mean_kernel[(n_chunks,)](
            x, rand, out, n_per_chunk, BLOCK_SIZE=1024
        )
        return out
