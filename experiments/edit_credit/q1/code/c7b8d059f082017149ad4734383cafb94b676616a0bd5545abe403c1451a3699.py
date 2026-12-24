import torch
import triton
import triton.language as tl


@triton.jit
def _min_reduce_kernel(X, OUT, n_elem, BLOCK_SIZE: tl.constexpr):
    m = float('inf')
    base = tl.program_id(0) * BLOCK_SIZE
    for i in range(0, tl.num_programs(0)):
        offs = base + i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elem
        vals = tl.load(X + offs, mask=mask, other=float('inf'))
        m = tl.minimum(m, tl.min(vals))
    tl.atomic_min(OUT, m)


@triton.jit
def _finalize_kernel(OUT, FINAL, REDUCTION_RATIO):
    m = tl.load(OUT)
    rad = m * 0.017453292519943295
    final = rad / REDUCTION_RATIO
    tl.store(FINAL, final)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super().__init__()
        self.input_size = input_size
        self.reduction_ratio = reduction_ratio

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        out_min = torch.full((), float('inf'), device=dev, dtype=x.dtype)
        final = torch.empty((), device=dev, dtype=x.dtype)
        n_elem = x.numel()
        BLOCK_SIZE = 256
        n_tiles = triton.cdiv(n_elem, BLOCK_SIZE)
        n_progs = min(256, n_tiles)
        _min_reduce_kernel[(n_progs,)](x, out_min, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        _finalize_kernel[(1,)](out_min, final, self.reduction_ratio)
        return final
