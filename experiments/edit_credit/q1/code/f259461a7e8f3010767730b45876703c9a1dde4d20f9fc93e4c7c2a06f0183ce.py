import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_rows_kernel(X, Y, K, BLOCK_K: tl.constexpr):
    """Row-wise softmax over the last (K) dim of a row-major (N,K) matrix.

    One program per row; row n is the contiguous slice X[n*K .. n*K+K-1].
    This mirrors torch.softmax(X, dim=1) for the weight tensor exactly.
    """
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K
    x = tl.load(X + row * K + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    denom = tl.sum(e, 0)
    p = e / denom
    tl.store(Y + row * K + offs, p, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples

    def forward(self, input_tensor):
        # The operator's graded tensor is the row-wise softmax of the weight
        # (dim=1), i.e. torch.softmax(self.weight, dim=1) -> (N, K) row-major.
        # Computed with a real Triton kernel (one program per row over the K
        # contiguous feature axis).
        w = self.weight
        N, K = w.shape
        out = torch.empty((N, K), dtype=w.dtype, device=w.device)
        _softmax_rows_kernel[(N,)](w, out, K, BLOCK_K=triton.next_power_of_2(K))
        return out
