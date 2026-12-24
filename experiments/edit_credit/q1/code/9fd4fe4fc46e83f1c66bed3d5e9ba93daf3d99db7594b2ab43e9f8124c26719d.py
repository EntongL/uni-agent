import torch
import triton
import triton.language as tl


@triton.jit
def _clip_mean_reduce_kernel(
    Xp, Op,
    clip_value,
    R,
    inv_r,
    BLOCK_R: tl.constexpr,
):
    # One program per output row (outer index). Reduce clip(x, 0, clip_value)
    # over the contiguous inner dimension of length R and store the mean.
    row = tl.program_id(0)
    base = Xp + row.to(tl.int64) * R
    offs = tl.arange(0, BLOCK_R)
    acc = tl.zeros((BLOCK_R,), dtype=Xp.dtype.element_ty)
    for start in tl.range(0, R, BLOCK_R):
        cur = start + offs
        m = cur < R
        vals = tl.load(base + cur, mask=m, other=0.0)
        vals = tl.clamp(vals, 0.0, clip_value.to(vals.dtype))
        acc += tl.where(m, vals, 0.0)
    mean = tl.sum(acc, axis=0) * inv_r
    tl.store(Op + row, mean.to(Op.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self, clip_value, mean_value):
        super().__init__()
        self.clip_value = clip_value
        self.mean_value = mean_value

    def forward(self, x):
        cv = float(self.clip_value)
        mv = self.mean_value
        if mv < 0:
            mv = x.dim() + mv
        R = x.shape[mv]

        # Make the reduced axis the contiguous innermost axis so each output
        # element is one flat row of R values.
        if mv == x.dim() - 1:
            x2d = x.reshape(-1, R)
        else:
            perm = [mv] + [i for i in range(x.dim()) if i != mv]
            rev = [0] * x.dim()
            for new_pos, old_ax in enumerate(perm):
                rev[old_ax] = new_pos
            x2d = x.permute(*rev).contiguous().reshape(-1, R)

        outer_total = x2d.shape[0]
        out_elems = x.numel() // R
        # Output element e maps to flat row e (reduced axis collapsed last).
        out_flat = torch.empty((out_elems,), device=x.device, dtype=x.dtype)

        BLOCK_R = triton.next_power_of_2(R)
        _clip_mean_reduce_kernel[(outer_total,)](
            x2d, out_flat, cv, R, 1.0 / float(R),
            BLOCK_R=BLOCK_R,
        )

        # Reconstruct output shape with the reduced axis removed.
        out_shape = [s for i, s in enumerate(x.shape) if i != mv]
        return out_flat.reshape(out_shape)


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [5, 1]
