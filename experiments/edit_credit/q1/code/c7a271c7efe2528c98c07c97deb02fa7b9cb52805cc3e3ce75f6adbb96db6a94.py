import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(x_ptr, out_ptr, in_features):
    # One program per row. All loads are scalar and all reductions are scalar
    # loops, which is the Triton pattern that executes correctly on the NPU.
    row = tl.program_id(0)
    base = x_ptr + row * in_features

    # even-length median: average of the two middle order statistics.
    # rank of a value y (1-based) = (count of row elements strictly > y) + 1.
    # The k-th smallest element has rank == k.
    k1 = in_features // 2
    k2 = k1 + 1

    m1 = tl.zeros((), dtype=tl.float32)
    m2 = tl.zeros((), dtype=tl.float32)
    for j in range(in_features):
        yj = tl.load(base + j)
        cnt = tl.zeros((), dtype=tl.int32)
        for i in range(in_features):
            xi = tl.load(base + i)
            cnt += tl.where(xi > yj, 1, 0)
        rank = cnt + 1
        m1 = tl.where(rank == k1, yj, m1)
        m2 = tl.where(rank == k2, yj, m2)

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
        _median_tanh_kernel[(batch,)](x, out, in_features)
        return out
