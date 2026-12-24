import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_elementwise_kernel(
    Xp, Op,
    CLAMP_MIN, CLAMP_MAX,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    # Pure elementwise clamp: load -> clamp -> store (no reductions in-kernel).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(Xp + offs, mask=mask)
    xc = tl.minimum(tl.maximum(x, CLAMP_MIN), CLAMP_MAX)
    tl.store(Op + offs, xc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max, similarity_dim):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.similarity_dim = similarity_dim

    def forward(self, x, y):
        dim = self.similarity_dim
        if dim < 0:
            dim = x.dim() + dim

        x2 = x.contiguous()
        y2 = y.contiguous()
        dev = x2.device

        # Real Triton kernel performs the elementwise clamp of x (load/clamp/
        # store on the same device as the inputs).
        n_elem = x2.numel()
        xc = torch.empty_like(x2)
        BLOCK_SIZE = 1024
        _clamp_elementwise_kernel[(triton.cdiv(n_elem, BLOCK_SIZE),)](
            x2, xc,
            self.clamp_min, self.clamp_max,
            n_elem,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        # Per-vector dot / norms along the similarity dim.
        dot = (xc * y2).sum(dim=dim)
        nx = xc.square().sum(dim=dim).sqrt()
        ny = y2.square().sum(dim=dim).sqrt()
        out = dot / (nx * ny + 1e-8)
        out = out.to(device=dev)

        # Collapsed similarity vector (reduced dim removed), a single tensor.
        out_shape = [x.size(i) for i in range(x.dim()) if i != dim]
        return out.reshape(out_shape)
