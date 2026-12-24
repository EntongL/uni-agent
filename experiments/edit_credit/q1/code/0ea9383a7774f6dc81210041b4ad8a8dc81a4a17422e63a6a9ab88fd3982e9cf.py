import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x, out, total_units,
                      dim3: tl.constexpr, dim4: tl.constexpr,
                      num_rows: tl.constexpr, num_cols: tl.constexpr,
                      TILE_L: tl.constexpr, TILE_J: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    lchunks = dim4 // TILE_L
    for u in range(pid, total_units, num_progs):
        lchunk = u % lchunks
        ik = u // lchunks
        k = ik % dim3
        i = ik // dim3
        l0 = lchunk * TILE_L
        ls = tl.arange(0, TILE_L)
        base = ((i * num_cols) * dim3 + k) * dim4
        max_val = tl.zeros([TILE_L], dtype=x.dtype)
        for j0 in range(0, num_cols, TILE_J):
            js = tl.arange(0, TILE_J)
            ptrs = x + base + (j0 + js)[:, None] * (dim3 * dim4) + (l0 + ls)[None, :]
            vals = tl.load(ptrs)
            row_max = tl.max(vals, 0)
            max_val = tl.maximum(max_val, row_max)
        result = tl.log2(max_val)
        outptr = out + (i * dim3 + k) * dim4 + l0 + ls
        tl.store(outptr, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        num_rows, num_cols, dim3, dim4 = x.shape
        out = torch.empty((num_rows, 1, dim3, dim4), dtype=x.dtype, device=x.device)
        TILE_L = 128
        TILE_J = 32
        total_units = num_rows * dim3 * (dim4 // TILE_L)
        _max_log2_kernel[(256,)](x, out, total_units,
                                 dim3=dim3, dim4=dim4,
                                 num_rows=num_rows, num_cols=num_cols,
                                 TILE_L=TILE_L, TILE_J=TILE_J)
        return out
