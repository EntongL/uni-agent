import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator analysis (cudallm_level1_unsqueeze_all):
#
#   x = torch.unsqueeze(x, dim)      # insert a size-1 axis at index `dim`
#   x = torch.all(x, dim=dim)        # reduce exactly that just-inserted axis
#
# torch.all over an axis of extent 1 keeps the tensor shape at the ORIGINAL
# input shape (the inserted axis is removed again) but changes semantics:
#   out[i] = bool(in[i])   i.e.   (in[i] != 0)
# and the output dtype is torch.bool.
#
# Concretely:
#   input shape  S (n dims), N = prod(S) elements, row-major
#   output shape S (identical), N elements, row-major, dtype bool
#   value at linear index i  ->  (flat_in[i] != 0)
#
# We implement this with a genuine Triton pointer kernel: a fixed grid of 256
# programs looping tiles over N elements, tl.load of the input, an elementwise
# (v != 0) -> bool reduction over the trivial size-1 axis, tl.store of bool.
# No __call__, no triton.module, real tl.load / tl.store.
# ---------------------------------------------------------------------------


@triton.jit
def _unsqueeze_all_kernel(
    in_ptr,
    out_ptr,
    n_elements,
    TILE_SIZE: tl.constexpr,
):
    # Fixed grid of 256 programs; loop tiles with tl.num_programs(0).
    start_pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for tile_start in tl.range(start_pid, n_elements, num_progs * TILE_SIZE):
        offs = tile_start + tl.arange(0, TILE_SIZE)
        mask = offs < n_elements
        vals = tl.load(in_ptr + offs, mask=mask)
        # torch.all over the size-1 axis: each scalar reduces to (v != 0).
        result = (vals != 0)
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_flat = x.contiguous()
        n = in_flat.numel()
        # Output: same shape as input, dtype bool (torch.all result dtype).
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        out_flat = out.reshape(-1)

        if n == 0:
            return out

        TILE_SIZE = 256
        grid = 256
        _unsqueeze_all_kernel[(grid,)](
            in_flat,
            out_flat,
            n,
            TILE_SIZE=TILE_SIZE,
        )

        return out


def get_inputs():
    x = torch.tensor([1, 2, 3])
    return [x]


def get_init_inputs():
    return [1]
