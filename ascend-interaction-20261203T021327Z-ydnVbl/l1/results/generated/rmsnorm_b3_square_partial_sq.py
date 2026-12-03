import triton
import triton.language as tl

@triton.jit
def stage_load_add(x_row, res_row, offs, mask):
    x = tl.load(x_row + offs, mask=mask, other=0).to(tl.float32)
    residual = tl.load(res_row + offs, mask=mask, other=0).to(tl.float32)
    return x + residual
@triton.jit
def stage_square_partial_sq(u):
    sq = u * u
    return tl.sum(sq, axis=0)
@triton.jit
def stage_row_mean(acc, n_cols):
    return acc / n_cols
@triton.jit
def stage_rsqrt_scale(mean, eps):
    return tl.rsqrt(mean + eps)
@triton.jit
def stage_weight_cast_store(u, r, w_ptr, y_row, offs, mask):
    w = tl.load(w_ptr + offs, mask=mask, other=0).to(tl.float32)
    y = (u * r * w).to(tl.float16)
    tl.store(y_row + offs, y, mask=mask)

@triton.jit
def residual_rmsnorm_composed(x_ptr, res_ptr, w_ptr, y_ptr, N, eps, num_blocks, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    x_row = x_ptr + row * N
    res_row = res_ptr + row * N
    y_row = y_ptr + row * N
    acc = 0.0
    for blk in range(num_blocks):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        u = stage_load_add(x_row, res_row, offs, mask)
        acc += stage_square_partial_sq(u)
    mean = stage_row_mean(acc, N)
    r = stage_rsqrt_scale(mean, eps)
    for blk in range(num_blocks):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        u = stage_load_add(x_row, res_row, offs, mask)
        stage_weight_cast_store(u, r, w_ptr, y_row, offs, mask)
