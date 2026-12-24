import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton kernels for:  out = sigmoid(x) + param   (param broadcasts over x)
# ---------------------------------------------------------------------------

@triton.jit
def _sigmoid_add_scalar_kernel(
    x_ptr, param_ptr, out_ptr,
    n_elem,          # number of elements in x (flattened)
    BLOCK_SIZE: tl.constexpr,
    LOOP_TILES,      # tiles per program when looping over a fixed program grid
):
    pid = tl.program_id(0)
    offs_block = tl.arange(0, BLOCK_SIZE)

    for tile in tl.range(LOOP_TILES):
        base = (pid * LOOP_TILES + tile) * BLOCK_SIZE
        offs = base + offs_block
        mask = offs < n_elem
        xv = tl.load(x_ptr + offs, mask=mask)
        pv = tl.load(param_ptr, mask=mask)          # scalar broadcast param[0]
        res = tl.sigmoid(xv) + pv
        tl.store(out_ptr + offs, res, mask=mask)


@triton.jit
def _sigmoid_add_same_kernel(
    x_ptr, param_ptr, out_ptr,
    n_elem,          # number of elements in x (flattened) == numel(param)
    BLOCK_SIZE: tl.constexpr,
    LOOP_TILES,
):
    pid = tl.program_id(0)
    offs_block = tl.arange(0, BLOCK_SIZE)

    for tile in tl.range(LOOP_TILES):
        base = (pid * LOOP_TILES + tile) * BLOCK_SIZE
        offs = base + offs_block
        mask = offs < n_elem
        xv = tl.load(x_ptr + offs, mask=mask)
        pv = tl.load(param_ptr + offs, mask=mask)   # elementwise param
        res = tl.sigmoid(xv) + pv
        tl.store(out_ptr + offs, res, mask=mask)


_BLOCK_SIZE = 1024
_PROG_COUNT = 256   # fixed program grid


class ModelNew(nn.Module):
    def __init__(self, parameter_size):
        super().__init__()
        # parameter_size may be a torch.Size / list / int. Match reference randn init.
        if isinstance(parameter_size, int):
            param_shape = (parameter_size,)
        else:
            param_shape = tuple(int(s) for s in torch.Size(parameter_size))
        self.param = nn.Parameter(torch.randn(param_shape))
        self._param_numel = int(torch.numel(self.param))

    def forward(self, x):
        x2d = x.contiguous()
        n_elem = int(x2d.numel())
        out = torch.empty_like(x2d)
        if n_elem == 0:
            return out.reshape(x.shape)

        # Decide broadcast mode based on flattened param size vs x numel.
        use_same = (self._param_numel == n_elem)

        block = _BLOCK_SIZE
        # tiles-per-program loop bound so that PROG_COUNT programs cover n_elem.
        # total tiles = ceil(n_elem / block); distribute across _PROG_COUNT programs.
        total_tiles = (n_elem + block - 1) // block
        # cap grid at min(_PROG_COUNT, total_tiles) but do NOT wrap in min() per policy;
        # instead use fixed 256 programs and loop with a computed per-program tile count.
        # We keep grid == _PROG_COUNT and let each program loop its share of tiles.
        grid = (_PROG_COUNT,)
        # per-program tiles: split total_tiles across _PROG_COUNT programs as evenly as possible.
        tiles_per_prog = (total_tiles + _PROG_COUNT - 1) // _PROG_COUNT

        if use_same:
            _sigmoid_add_same_kernel[grid](
                x2d, self.param, out, n_elem,
                BLOCK_SIZE=block, LOOP_TILES=tiles_per_prog,
            )
        else:
            _sigmoid_add_scalar_kernel[grid](
                x2d, self.param, out, n_elem,
                BLOCK_SIZE=block, LOOP_TILES=tiles_per_prog,
            )
        return out.reshape(x.shape)
