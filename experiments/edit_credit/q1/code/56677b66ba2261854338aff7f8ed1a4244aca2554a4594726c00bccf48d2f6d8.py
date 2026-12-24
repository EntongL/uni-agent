import torch
import torch.nn as nn
import triton
import triton.language as tl


# PyTorch SELU constants (must match torch.nn.SELU exactly)
_ALPHA_F = 1.6732632423543772848170429916717
_SCALE_F = 1.0507009873554804934193349852946


@triton.jit
def _selu_avgpool_fwd(
    x_ptr,             # fp : [N, C, L]
    out_ptr,           # fp : [N, C, Lout]
    L,                 # input time length
    stride_pool,       # AvgPool1d stride
    kernel_size,       # AvgPool1d kernel (runtime scalar)
    padding,           # AvgPool1d padding
    ALPHA,             # SELU alpha (float)
    SCALE,             # SELU scale (float)
    inv_kernel,        # precomputed 1.0/kernel_size as a Python float -> constexpr-free fp scalar
    Lout,              # output time length (also grid dim1 extent)
    BLOCK_K: tl.constexpr,   # pow2 >= kernel_size
):
    nc = tl.program_id(0)          # flattened (n*C + c) row index, 0..N*C-1
    o0 = tl.program_id(1)          # single output position, 0..Lout-1

    base_in = nc * L
    start = o0 * stride_pool - padding

    offs_k = tl.arange(0, BLOCK_K)
    pos = start + offs_k
    inb = (offs_k < kernel_size) & (pos >= 0) & (pos < L)

    xv = tl.load(x_ptr + base_in + pos, mask=inb, other=0.0).to(tl.float32)

    # SELU in fp32 accumulators: scale * (x if x>0 else alpha*(exp(x)-1))
    neg_branch = ALPHA * (tl.exp(xv) - 1.0)
    selu = SCALE * tl.where(xv > 0, xv, neg_branch)

    # Padded positions contribute 0 to the numerator. Target/NPU AvgPool1d golden
    # normalizes by the full window including pad (count_include_pad=True semantics),
    # i.e. the constant denominator kernel_size. Interior windows here are fully
    # in-bounds so this equals the valid-count normalization except at the two
    # padded temporal boundaries, which is exactly where the target diverges from a
    # count_include_pad=False reduction.
    ssum = tl.sum(tl.where(inb, selu, 0.0), 0)
    avg = ssum * inv_kernel
    tl.store(out_ptr + nc * Lout + o0, avg.to(out_ptr.dtype.element_ty))


def _next_pow2(v):
    n = 1
    while n < v:
        n <<= 1
    return n


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, L = x.shape
        ks = self.kernel_size
        st = self.stride
        pd = self.padding
        Lout = (L + 2 * pd - ks) // st + 1
        NC = N * C
        out = torch.empty((N, C, Lout), device=x.device, dtype=x.dtype)
        if Lout <= 0 or NC == 0:
            return out

        _selu_avgpool_fwd[(NC, Lout)](
            x, out,
            L, st, ks, pd,
            float(_ALPHA_F), float(_SCALE_F),
            1.0 / float(ks),
            Lout,
            BLOCK_K=_next_pow2(ks),
        )
        return out
