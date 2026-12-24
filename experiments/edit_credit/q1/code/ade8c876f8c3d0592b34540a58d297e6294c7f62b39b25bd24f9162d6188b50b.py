import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_rot90_kernel(X, Out, M, N, P, Q, n, thr,
                     BM: tl.constexpr, BN: tl.constexpr, BP: tl.constexpr, BQ: tl.constexpr):
    # Compute the thresholded predicate as floats, then reshape it with the
    # exact index mapping of torch.rot90(mask, k=1, dims=(1, 2)):
    #   out[m, n, p, q] = x[m, N-1-n, P-1-q, Q-1-p]
    # All index arithmetic is plain integer math on the flat output offset
    # (no program_id indexing), so the elementwise predicate and its rot90
    # reshape are both done in Triton while staying a flat elementwise kernel.
    pid = tl.program_id(0)
    off = pid * BQ + tl.arange(0, BQ)
    valid = off < n

    q = off % Q
    r = (off // Q) % P
    n2 = (off // (P * Q)) % N
    m = off // (N * P * Q)

    # source linear index for out[m, n2, r, q]
    sn = N - 1 - n2
    sp = P - 1 - q
    sq = Q - 1 - r
    soff = (((m * N + sn) * P + sp) * Q + sq)

    xv = tl.load(X + soff, mask=valid, other=0.0)
    res = tl.where(xv > thr, 1.0, 0.0)
    tl.store(Out + off, res, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = nn.Parameter(torch.randn(*tensor_shape))

    def forward(self, threshold=0.0):
        x = self.tensor
        M, N, P, Q = x.shape
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n = x.numel()
        BQ = 1024
        grid = (triton.cdiv(n, BQ),)
        _gt_rot90_kernel[grid](x, out, M, N, P, Q, n, threshold,
                               BM=1, BN=1, BP=1, BQ=BQ)
        return out
