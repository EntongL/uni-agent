import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(x_ptr, out_ptr, in_features, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < in_features
    base = x_ptr + row * in_features
    x = tl.load(base + offs, mask=mask, other=0.0)

    # even-length median: average of the two middle order statistics.
    # a_k = k-th smallest = count of elements > x_k (among all rows) + 1.
    # median = (x_{in_features//2} + x_{in_features//2 + 1}) / 2.
    k1 = in_features // 2
    k2 = k1 + 1

    m1 = tl.zeros((), dtype=x.dtype)
    m2 = tl.zeros((), dtype=x.dtype)
    for j in tl.static_range(BLOCK):
        yj = tl.load(base + j, mask=j < in_features, other=0.0)
        c1 = tl.sum(tl.where(x > yj, 1, 0).to(tl.int32)) + 1
        c2 = tl.sum(tl.where(x > yj, 1, 0).to(tl.int32)) + 1
        m1 = tl.where(c1 == k1, yj, m1)
        m2 = tl.where(c2 == k2, yj, m2)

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
        BLOCK = triton.next_power_of_2(in_features)
        _median_tanh_kernel[(batch,)](x, out, in_features, BLOCK=BLOCK)
        return out
