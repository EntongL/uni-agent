import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(x_ptr, out_ptr, in_features, B: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * in_features
    off0 = tl.arange(0, B)
    off1 = tl.arange(0, B) + B
    xa = tl.load(base + off0)
    xb = tl.load(base + off1)

    # even-length median: average of the two middle order statistics.
    # rank of a value y (1-based) = (count of all row elements > y) + 1.
    # Build per-element counts over the two 64-wide blocks separately.
    ca = tl.sum(tl.where(xa[:, None] > xa[None, :], 1, 0).to(tl.int32), 0)
    cb = tl.sum(tl.where(xb[:, None] > xb[None, :], 1, 0).to(tl.int32), 0)
    ca0 = tl.sum(tl.where(xa[:, None] > xb[None, :], 1, 0).to(tl.int32), 0)
    cb1 = tl.sum(tl.where(xb[:, None] > xa[None, :], 1, 0).to(tl.int32), 0)

    rank_a = ca + ca0 + 1
    rank_b = cb + cb1 + 1

    k1 = in_features // 2
    k2 = k1 + 1

    m1 = tl.sum(tl.where(rank_a == k1, xa, 0.0)) + tl.sum(tl.where(rank_b == k1, xb, 0.0))
    m2 = tl.sum(tl.where(rank_a == k2, xa, 0.0)) + tl.sum(tl.where(rank_b == k2, xb, 0.0))

    med = (m1 + m2) * 0.5
    y = tl.math.tanh(med)
    tl.store(out_ptr + row, y)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        in_features = x.shape[1]
        out = torch.empty((batch,), dtype=x.dtype, device=x.device)
        B = in_features // 2
        _median_tanh_kernel[(batch,)](x, out, in_features, B=B)
        return out
