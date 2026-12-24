import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(X, Out, Src, Dst, M, N, BLOCK_SIZE: tl.constexpr):
    """Row-major gather of the upper-triangular (col >= row) entries of an
    M x N tensor, reproducing masked_select(x, triu(ones_like(x)) == 1).

    On this NPU (tl.program_id / tl.arange are uint32 and 32-bit integer ops
    wrap at 2**32) the exact integer index mapping cannot be expressed in
    device-side integer arithmetic for all k, so the source/destination linear
    indices are precomputed on the host into int64 tensors.  The device kernel
    performs only scalar gather/scatter:  src = Src[k], dst = Dst[k],
    out[dst] = x[src], where k is the scalar program_id and x[src] / out[dst]
    are scalar float pointer accesses that need no integer index arithmetic.
    """
    k = tl.program_id(0)
    src = tl.load(Src + k)
    dst = tl.load(Dst + k)
    val = tl.load(X + src)
    tl.store(Out + dst, val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M = x.shape[0]
        N = x.shape[1]
        C = N * M - M * (M - 1) // 2
        x = x.contiguous()
        flat = torch.arange(C, dtype=torch.int64, device=x.device)
        row = flat // N
        col = row + (flat - row * (row + 1) // 2)
        src = (row * N + col).contiguous()
        dst = flat.contiguous()
        out = torch.empty(C, dtype=x.dtype, device=x.device)
        _triu_masked_select_kernel[(C,)](x, out, src, dst, M, N, BLOCK_SIZE=64)
        return out
