import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_row_kernel(X, OUT, R: tl.constexpr, C: tl.constexpr):
    pid = tl.program_id(0)
    c = tl.arange(0, C)
    x = tl.load(X + pid * R + c)

    # Full ascending argsort permutation.
    # This build's tl.topk(x, k, dim) == sort_impl(descending=True) and returns a
    # [.., 2**log2(k), 2] pair block (value, index) of the k largest elements in
    # DESCENDING order.  With k = C = 2**log2(C) the whole row is covered, so the
    # descending-index list is the reverse of the ascending argsort permutation.
    # Flipping the pair block reverses that list (and pairs stay aligned), giving
    # pair[c] = (c-th-smallest value, c-th-smallest index).  Thus
    # perm[c] = pair[c][1] == torch.argsort(x, dim=-1)[c], and sin(perm) is exact.
    pair = tl.topk(x, C, 0)          # [C, 2]  (value, index), descending
    pair = tl.flip(pair, 0)          # [C, 2]  ascending by value
    perm = tl.flip(pair, 1)[0]       # [C]     c-th-smallest index
    tl.store(OUT + pid * R + c, tl.sin(perm.to(tl.float32)))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        R, C = x.shape
        out = torch.empty_like(x)
        _argsort_sin_row_kernel[(R,)](x, out, R=R, C=C)
        return out
