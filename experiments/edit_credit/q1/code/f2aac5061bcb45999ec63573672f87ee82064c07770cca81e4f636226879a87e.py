import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x, out, total_units,
                      num_rows: tl.constexpr, num_cols: tl.constexpr,
                      dim3: tl.constexpr, dim4: tl.constexpr,
                      TILE_K: tl.constexpr, TILE_L: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    kl_per_i = (dim3 // TILE_K) * (dim4 // TILE_L)
    for u in range(pid, total_units, num_progs):
        i = u // kl_per_i
        kl = u % kl_per_i
        kchunk = kl // (dim4 // TILE_L)
        lchunk = kl % (dim4 // TILE_L)
        k0 = kchunk * TILE_K
        l0 = lchunk * TILE_L
        ks = tl.arange(0, TILE_K)
        ls = tl.arange(0, TILE_L)
        # x[i, j, k, l] at flat: i * num_cols * dim3 * dim4 + j * dim3 * dim4 + k * dim4 + l
        base_i = i * num_cols * dim3 * dim4
        base_kl = k0 * dim4 + l0
        max_val = tl.full([TILE_K, TILE_L], float('-inf'), dtype=x.dtype)
        for j in range(num_cols):
            ptrs = x + base_i + j * dim3 * dim4 + base_kl + ks[:, None] * dim4 + ls[None, :]
            vals = tl.load(ptrs)
            max_val = tl.maximum(max_val, vals)
        result = tl.log2(max_val)
        # out[i, 0, k, l] at flat: i * dim3 * dim4 + k * dim4 + l
        outptr = out + i * dim3 * dim4 + base_kl + ks[:, None] * dim4 + ls[None, :]
        tl.store(outptr, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        num_rows, num_cols, dim3, dim4 = x.shape
        out = torch.empty((num_rows, 1, dim3, dim4), dtype=x.dtype, device=x.device)
        TILE_K = 64
        TILE_L = 128
        kl_per_i = (dim3 // TILE_K) * (dim4 // TILE_L)
        total_units = num_rows * kl_per_i
        _max_log2_kernel[(256,)](x, out, total_units,
                                 num_rows=num_rows, num_cols=num_cols,
                                 dim3=dim3, dim4=dim4,
                                 TILE_K=TILE_K, TILE_L=TILE_L)
        return out
