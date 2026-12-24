import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_histc_kernel(
    X_ptr, H_ptr,
    add_scalar,
    numel,
    N_BINS,
    HMIN, HMAX,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    bin_width = (HMAX - HMIN) / N_BINS

    # total number of tiles in the whole tensor
    n_tiles = (numel + BLOCK_SIZE - 1) // BLOCK_SIZE
    # tile index owned by this program, strided by num_programs
    tile = pid
    while tile < n_tiles:
        offs = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < numel
        x = tl.load(X_ptr + offs, mask=mask, other=0.0)
        x = x + add_scalar

        idx = (x - HMIN) / bin_width
        idx_int = tl.floor(idx).to(tl.int32)

        in_range = (x >= HMIN) & (x < HMAX)
        is_last_edge = (x == HMAX)
        in_range = in_range | is_last_edge
        idx_int = tl.where(is_last_edge, N_BINS - 1, idx_int)
        valid = in_range & (idx_int >= 0) & (idx_int < N_BINS) & mask

        tl.atomic_add(H_ptr + idx_int, 1.0, mask=valid)
        tile += nprog


class ModelNew(nn.Module):
    def __init__(self, add_scalar):
        super().__init__()
        self.add_scalar = add_scalar

    def forward(self, x):
        numel = x.numel()
        N_BINS = 10
        HMIN = 0.0
        HMAX = 1.0
        hist = torch.zeros(N_BINS, device=x.device, dtype=torch.float32)

        BLOCK_SIZE = 128
        NUM_PROGS = triton.cdiv(numel, BLOCK_SIZE)
        _add_histc_kernel[(NUM_PROGS,)](
            x, hist,
            self.add_scalar,
            numel,
            N_BINS,
            HMIN, HMAX,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return hist


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [1.0]
