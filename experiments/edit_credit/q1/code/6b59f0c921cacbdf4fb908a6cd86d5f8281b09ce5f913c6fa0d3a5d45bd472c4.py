import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_fused_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    # Each program handles a contiguous tile of the flattened tensor.
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # IEEE isinf without tl.isinf: infinite iff (x==x) & (x!=0) & ((x*2)==x).
    # finite nz -> x*2 != x; 0 excluded by x!=0; +/-inf -> all true; nan -> x==x false.
    r = (x == x) & (x != 0) & ((x * 2) == x)
    tl.store(OUT + offs, r, mask=mask)


def _squeeze_shape(shape):
    # torch.squeeze(x) with no dim removes ALL size-1 dimensions.
    kept = [d for d in shape if d != 1]
    if len(kept) == 0:
        return (1,)
    return tuple(kept)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        N = x.numel()
        out_shape = _squeeze_shape(orig_shape)

        # Flat view of the input for pointer arithmetic; squeeze is a metadata-only view.
        xf = x.reshape(-1)

        out = torch.empty(out_shape, dtype=torch.bool, device=x.device)
        outf = out.reshape(-1)

        BLOCK_SIZE = 1024
        # grid covers all N elements in tiles of BLOCK_SIZE
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _isinf_fused_kernel[grid](xf, outf, N, BLOCK_SIZE=BLOCK_SIZE)

        return out


def get_inputs():
    x = torch.randn(1, 1, 256, 256)
    return [x]


def get_init_inputs():
    return []
