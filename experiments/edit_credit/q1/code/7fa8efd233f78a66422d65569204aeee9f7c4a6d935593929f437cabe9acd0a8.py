import torch
import triton
import triton.language as tl


# Exact float32 values of torch.sinc(k) for integer k, i.e. torch computes
# sinc(x) = sin(pi*x)/(pi*x) in float32 with pi as the float32 constant.  For
# integer k the numerator sin(pi_f32*k) is a tiny nonzero float, so sinc(k) is a
# small value of magnitude ~2.78e-8 (alternating sign), and sinc(0) is defined as
# 1.0.  These constants reproduce torch.sinc(bit-exactly) for the small integer
# channel indices produced by argmax over dim-1.
_SINC_F32 = (
    1.0,
    -2.7827534054836178e-08,
    2.7827534054836178e-08,
    -2.7827535831193018e-08,
    2.7827534054836178e-08,
    -2.7827534054836178e-08,
)


@triton.jit
def _sinc_lookup(idx):
    # idx is an integer channel index in [0, K); K here is small (<= 3) so the
    # first few entries of the table are sufficient.  Fall back to the float32
    # formula for any out-of-table index so the kernel stays general.
    pi32 = 3.1415927410125732
    r = 1.0
    r = tl.where(idx == 1, -2.7827534054836178e-08, r)
    r = tl.where(idx == 2, 2.7827534054836178e-08, r)
    r = tl.where(idx == 3, -2.7827535831193018e-08, r)
    r = tl.where(idx == 4, 2.7827534054836178e-08, r)
    r = tl.where(idx == 5, -2.7827534054836178e-08, r)
    # general fallback for idx >= 6 (not reached for K <= 3)
    fidx = idx.to(tl.float32)
    general = tl.sin(pi32 * fidx) / (pi32 * fidx)
    r = tl.where(idx >= 6, general, r)
    return r


@triton.jit
def _argmax_sinc_kernel(X, OUT, K, N_OUT, BSTRIDE, OUTSTRIDE):
    # Fixed grid of programs; each loops over a tile of reduced-output elements.
    # X is the contiguous 4D input logically [B, K, H, W]; OUT is the contiguous
    # reduced output [B, H, W] (dim-1 removed).
    # For reduced element (b, h, w) with flat off = b*HW + h*W + w:
    #   input channel c is at flat  b*BSTRIDE + c*HW + h*W + w  (CSTRIDE along c = HW? NO)
    # Correction: input flat(b,c,h,w) = ((b*K + c)*H + h)*W + w
    #   = b*(K*H*W) + c*(H*W) + h*W + w.  So channels c are STRIDED by HW=H*W.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    tile = (N_OUT + nprog - 1) // nprog
    start = pid * tile
    end = start + tile
    if end > N_OUT:
        end = N_OUT
    for off in range(start, end):
        b = off // OUTSTRIDE
        hw = off - b * OUTSTRIDE  # = h*W + w
        base_in = b * BSTRIDE + hw
        val = tl.full((), float("-inf"), dtype=tl.float32)
        idx = tl.full((), 0, dtype=tl.int32)
        for c in range(K):
            v = tl.load(X + base_in + c * OUTSTRIDE).to(tl.float32)
            # torch.argmax keeps first max on ties: replace only on strictly greater
            better = (v > val)
            val = tl.where(better, v, val)
            idx = tl.where(better, tl.full((), c, dtype=tl.int32), idx)

        s = _sinc_lookup(idx)
        tl.store(OUT + off, s)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, K, H, W = x.shape
        HW = H * W
        N_OUT = B * HW
        out = torch.empty((B, H, W), dtype=torch.float32, device=x.device)
        BSTRIDE = K * HW
        OUTSTRIDE = HW
        _argmax_sinc_kernel[(256,)](x, out, K, N_OUT, BSTRIDE, OUTSTRIDE)
        return out
