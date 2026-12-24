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
        d = x.dim()
        R = x.shape[mv]

        # Place the reduced axis last so each output element is one flat row of
        # R contiguous values; result keeps all other axes in original order.
        order = [ax for ax in range(d) if ax != mv] + [mv]
        x2d = x.permute(*order).contiguous().reshape(-1, R)

        outer_total = x2d.shape[0]
        out_flat = torch.empty((outer_total,), device=x.device, dtype=x.dtype)

        BLOCK_R = triton.next_power_of_2(R)
        _clip_mean_reduce_kernel[(outer_total,)](
            x2d, out_flat, cv, R, 1.0 / float(R),
            BLOCK_R=BLOCK_R,
        )

        out_shape = tuple(s for i, s in enumerate(x.shape) if i != mv)
        return out_flat.reshape(out_shape)


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [5, 1]
