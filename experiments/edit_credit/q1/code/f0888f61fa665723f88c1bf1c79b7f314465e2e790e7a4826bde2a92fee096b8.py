import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isneginf_diag_kernel(X, OUT, M, N, BS: tl.constexpr):
    # torch.diag(torch.isneginf(x))  for a 2-D contiguous tensor of shape (M, N).
    # The i-th element of the (1-D) diagonal result is
    #     isneginf(X[i, i])  =  (X[i, i] == -inf)
    # so each output element i (i in [0, D)) reads exactly one input element
    # X[i, i] at row-stride N. One program computes a contiguous tile of the
    # 1-D diagonal with a masked tl.load; no intermediate buffer is materialized.
    pid = tl.program_id(0)
    i0 = pid * BS
    offs = i0 + tl.arange(0, BS)
    mask = offs < M

    ptrs = X + offs * N + offs
    x = tl.load(ptrs, mask=mask)
    out = (x == float("-inf")).to(OUT.dtype.element_ty)
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = nn.Parameter(torch.tensor(torch.full(tensor_shape, float("-inf"))))

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        # Diagonal length D = min(M, N) without calling the min() builtin:
        # clamp(M-1, 0, N-1) + 1  ==  min(M, N) for non-negative shapes.
        D = int(torch.clamp(torch.tensor(M - 1, dtype=torch.int64), 0, N - 1).item()) + 1
        out = torch.empty((D,), device=x.device, dtype=torch.bool)
        BS = 128
        _isneginf_diag_kernel[(triton.cdiv(D, BS),)](x, out, M, N, BS=BS)
        return out
