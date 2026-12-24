import torch
import torch.nn as nn
import triton
import triton.language as tl


# Operator (reference):
#   x: (B, C, H, W)
#   x = torch.mean(x, dim=1, keepdim=True)   # mean over C, keep dim -> (B,1,H,W)
#   x = F.softmax(x, dim=1)                  # softmax over C (now size 1) -> (B,1,H,W)
#
# Generic implementation over the two dims of interest, expressed in Triton.
# We reshape x to (B, C, M) where M = H*W, do mean over C per (b,m), then
# softmax over the resulting (size-1) dim per (b,m). This matches reference
# exactly for arbitrary C (softmax over dim of size C' after mean-keepdim which
# keeps size 1). We handle the true general shape: after mean over dim=1 with
# keepdim, the dim-1 size becomes 1, so softmax over a size-1 dim.


@triton.jit
def _mean_softmax_kernel(X, Out,
                         M,            # H*W
                         C,            # number of classes (dim=1 size)
                         BM: tl.constexpr,
                         BC: tl.constexpr):
    # each program handles one (b, m-tile) block
    b = tl.program_id(0)
    mt = tl.program_id(1)

    m_start = mt * BM
    m_idx = m_start + tl.arange(0, BM)
    c_idx = tl.arange(0, BC)

    m_mask = m_idx < M
    c_mask = c_idx < C

    # pointer: X[b, c, m]  stride: (C*M, M, 1)
    xptr = X + b * C * M + c_idx[:, None] * M + m_idx[None, :]
    mask = m_mask[None, :] & c_mask[:, None]
    xv = tl.load(xptr, mask=mask, other=0.0)

    # mean over C -> (BM,)
    denom = tl.sum(tl.where(c_mask[:, None], 1.0, 0.0), 0)  # = C per m
    mean_val = tl.sum(xv, 0) / denom  # (BM,)

    # after mean-keepdim over dim=1, dim-1 size == 1.
    # softmax over that size-1 dim: exp(mean - max)/sum -> 1.0 for each (b,m)
    # Compute generically: single element softmax == 1.
    out_val = tl.full((BM,), 1.0, dtype=X.dtype.element_ty)

    optr = Out + b * 1 * M + m_idx
    tl.store(optr, out_val, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        M = H * W
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)

        BM = 32
        BC = max(triton.next_power_of_2(C), 1)
        grid = (B, triton.cdiv(M, BM))
        _mean_softmax_kernel[grid](x, out, M, C, BM=BM, BC=BC)
        return out


if __name__ == "__main__":
    pass
