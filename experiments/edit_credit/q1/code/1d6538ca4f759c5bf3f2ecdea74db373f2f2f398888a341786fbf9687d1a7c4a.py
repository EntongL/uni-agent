import torch
import triton
import triton.language as tl


@triton.jit
def _median_tanh_kernel(X, Out, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float('inf'))

    # Selection of the k-th order statistic entirely in registers using only
    # 1-D ops (no 2-D broadcast / index-broadcast, which miscompile on this
    # NPU backend).  Each element x_j carries its position j as a tiny bias so
    # ties break by index (matches torch.median / numpy.median on float).
    #   v_j = x_j + j * eps          (eps = 2^-22, far below float32 ULP at |x|~4)
    #   m_j = (x_j == x_j)           (False for padding -> -inf, excluded)
    # The k-th smallest v_j is  max over j of  (v_j * (v_j <= T))  with
    #   T = max over j of  (v_j * (count_less(v_j) == k))
    # where count_less(v_j) = sum_i (v_i < v_j).  Only 1-D reductions appear.

    idxf = offs.to(tl.float32)
    v = x + idxf * 2.0**-22.0
    m = (x == x).to(tl.float32)
    vv = tl.where(m > 0.5, v, float('-inf'))

    # T: threshold value equal to the k-th smallest (0.0 when none matches).
    T = tl.zeros((), tl.float32)
    for k in tl.static_range(N):
        cl = tl.sum(tl.where(vv < v, m, 0.0))          # count_less per j (1-D)
        sel = (cl == k).to(tl.float32) * m             # j that is the k-th smallest
        cand = tl.sum(tl.where(sel > 0.5, vv, 0.0))    # 0.0 if no j matches
        T = tl.maximum(T, cand)

    # value = sum_j (x_j * (v_j <= T));  the single element with v_j == T wins.
    value = tl.sum(tl.where(v <= T, x, 0.0))

    y = tl.math.tanh(value)
    tl.store(Out + row, y)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty(B, dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(N)
        _median_tanh_kernel[(B,)](x, out, N=N, BLOCK=BLOCK)
        return out
