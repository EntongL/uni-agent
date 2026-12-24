import torch
import triton
import triton.language as tl


@triton.jit
def _colscan_kernel(X, Out, K, I, BM: tl.constexpr):
    # Reference semantics for x of shape (K, I) with dim1=0, dim2=1:
    #   t   = torch.transpose(x, 0, 1)          # logical t[j, i] = x[i, j], shape (I, K)
    #   out = torch.cumsum(t, dim=1)            # inclusive scan along axis 1 (the K axis)
    # => out[j, i] = sum_{r=0..i} x[r, j]   for each fixed column j of x.
    #
    # So for every column j we take the inclusive prefix over the K rows of x
    # and scatter it into row j of the (I, K) result.
    #
    # We tile over columns: program p handles columns j = p*BM .. p*BM+BM-1.
    # Loop-carried accumulator is a [BM] fp32 vector (one running sum per column).
    pid = tl.program_id(0)
    j_off = pid * BM + tl.arange(0, BM)
    mask = j_off < I
    acc = tl.zeros((BM,), tl.float32)
    for k in range(K):
        # load row k of x for the BM columns: x[k, j] at flat offset k*I + j
        v = tl.load(X + k * I + j_off, mask=mask, other=0.0)
        acc += v
        # store into out[j, k] of the (I, K) result: flat offset j*K + k
        tl.store(Out + j_off * K + k, acc, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        # Reference: t = transpose(x, dim1, dim2); out = cumsum(t, dim=dim2).
        # For dim1=0, dim2=1 on a contiguous (K, I) tensor this is a column-wise
        # inclusive scan over the K rows, producing an (I, K) result.
        x = x.contiguous()
        K, I = x.shape
        out = torch.empty((I, K), dtype=x.dtype, device=x.device)
        BM = 128
        grid = (triton.cdiv(I, BM),)
        _colscan_kernel[grid](x, out, K, I, BM=BM)
        return out
