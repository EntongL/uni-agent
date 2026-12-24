import torch
import triton
import triton.language as tl


@triton.jit
def _clip_mean_row_kernel(
    Xp, Op,
    clip_value,
    n_outer,
    R,              # reduction extent (contiguous inner dim length)
    inv_r,          # 1.0 / R
    BLOCK_R: tl.constexpr,
):
    # One program per outer row. Reduce clip(x,0,clip) over the contiguous
    # inner dimension of length R, store mean at Op[pid].
    row = tl.program_id(0)
    base = Xp + row * R
    offs = tl.arange(0, BLOCK_R)
    mask = offs < R
    acc = tl.zeros((BLOCK_R,), dtype=Xp.dtype.element_ty)
    cnt = tl.zeros((), dtype=Xp.dtype.element_ty)
    for start in tl.range(0, R, BLOCK_R):
        cur = start + offs
        m = cur < R
        vals = tl.load(base + cur, mask=m, other=0.0)
        vals = tl.maximum(vals, 0.0)
        vals = tl.minimum(vals, clip_value.to(vals.dtype))
        acc += tl.where(m, vals, 0.0)
        cnt += tl.where(m, 1.0, 0.0)
    mean = tl.sum(acc, axis=0) * inv_r
    tl.store(Op + row, mean.to(Op.dtype.element_ty))


@triton.jit
def _clip_mean_col_kernel(
    Xp, Op,
    clip_value,
    M,              # outer extent (rows)
    N,              # contiguous inner dim length
    inv_m,          # 1.0 / M
    BLOCK_M: tl.constexpr,
):
    # Reduce over the outer (stride N) dimension M for each of N columns.
    col = tl.program_id(0)
    offs = tl.arange(0, BLOCK_M)
    acc = tl.zeros((BLOCK_M,), dtype=Xp.dtype.element_ty)
    for start in tl.range(0, M, BLOCK_M):
        cur = start + offs
        m = cur < M
        ptrs = Xp + cur * N + col
        vals = tl.load(ptrs, mask=m, other=0.0)
        vals = tl.maximum(vals, 0.0)
        vals = tl.minimum(vals, clip_value.to(vals.dtype))
        acc += tl.where(m, vals, 0.0)
    mean = tl.sum(acc, axis=0) * inv_m
    tl.store(Op + col, mean.to(Op.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self, clip_value, mean_value):
        super().__init__()
        self.clip_value = clip_value
        self.mean_value = mean_value

    def forward(self, x):
        x = x.contiguous()
        cv = float(self.clip_value)
        mv = int(self.mean_value)
        ndim = x.dim()

        if ndim == 2:
            M, N = x.shape
            if mv == 1:
                # reduce over contiguous inner dim N -> out (M,)
                out = torch.empty((M,), device=x.device, dtype=x.dtype)
                R = N
                BLOCK_R = triton.next_power_of_2(max(1, R))
                _clip_mean_row_kernel[(M,)](
                    x, out, cv, M, R, 1.0 / float(R),
                    BLOCK_R=BLOCK_R,
                )
                return out
            else:
                # mv == 0 : reduce over rows M -> out (N,)
                out = torch.empty((N,), device=x.device, dtype=x.dtype)
                BLOCK_M = triton.next_power_of_2(max(1, M))
                _clip_mean_col_kernel[(N,)](
                    x, out, cv, M, N, 1.0 / float(M),
                    BLOCK_M=BLOCK_M,
                )
                return out
        else:
            # General fallback: flatten all-but-mean dims appropriately.
            # Reduce over axis mv. Reshape so reduced axis is innermost.
            shape = list(x.shape)
            R = shape[mv]
            # Move reduced dim to the end.
            x_m = torch.movedim(x, mv, -1).contiguous()
            outer_total = x.numel() // R
            out_shape = [s for i, s in enumerate(shape) if i != mv]
            out = torch.empty(tuple(out_shape) if out_shape else (1,),
                              device=x.device, dtype=x.dtype)
            flat_x = x_m.reshape(outer_total, R)
            flat_out = out.reshape(outer_total) if out.numel() == outer_total else out
            BLOCK_R = triton.next_power_of_2(max(1, R))
            _clip_mean_row_kernel[(outer_total,)](
                flat_x, flat_out, cv, outer_total, R, 1.0 / float(R),
                BLOCK_R=BLOCK_R,
            )
            return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [5, 1]
