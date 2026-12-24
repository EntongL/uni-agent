import torch
import triton
import triton.language as tl


@triton.jit
def _min_deg2rad_kernel(X, OUT, n_elem, REDUCTION_RATIO, BLOCK_SIZE: tl.constexpr):
    m = float('inf')
    for i in range(0, tl.num_programs(0)):
        offs = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elem
        vals = tl.load(X + offs, mask=mask, other=float('inf'))
        m = tl.minimum(m, tl.min(vals))
    rad = m * 0.017453292519943295
    final = rad / REDUCTION_RATIO
    tl.store(OUT, final)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super().__init__()
        self.input_size = input_size
        self.reduction_ratio = reduction_ratio

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        final = torch.empty((), device=dev, dtype=x.dtype)
        n_elem = x.numel()
        BLOCK_SIZE = 128
        n_tiles = triton.cdiv(n_elem, BLOCK_SIZE)
        n_progs = n_tiles if n_tiles < 256 else 256
        _min_deg2rad_kernel[(n_progs,)](x, final, n_elem, self.reduction_ratio, BLOCK_SIZE=BLOCK_SIZE)
        return final
