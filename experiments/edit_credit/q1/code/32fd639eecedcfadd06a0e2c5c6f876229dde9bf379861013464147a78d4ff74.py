import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(X, OUT, K, N_OUT, CSTRIDE, BSTRIDE, OUTSTRIDE):
    # Fixed grid of programs; each loops over a tile of reduced-output elements.
    # X is the contiguous 4D input reshaped logically as [B, K, H, W].
    # OUT is the contiguous reduced output [B, H, W] (dim-1 removed).
    # For reduced element (b, h, w):
    #   input channel c is at flat  b*BSTRIDE + c*CSTRIDE + h*W + w
    #   output flat index is        b*OUTSTRIDE + h*W + w
    # The K channel values are contiguous in memory (CSTRIDE=1 along c), so we
    # read them with stride 1 starting at base_in(b,h,w).
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    tile = (N_OUT + nprog - 1) // nprog
    start = pid * tile
    end = start + tile
    if end > N_OUT:
        end = N_OUT
    for off in range(start, end):
        # decode (b, h, w) from off, where W is the inner size and HW = OUTSTRIDE
        # We only need base_in = b*BSTRIDE + h*W + w and out_flat = off.
        # base_in(b,h,w) = off* (CSTRIDE==1 -> b*BSTRIDE + h*W + w).
        # Compute b and hw = off - b*OUTSTRIDE, then base_in = b*BSTRIDE + hw.
        b = off // OUTSTRIDE
        hw = off - b * OUTSTRIDE  # = h*W + w
        base_in = b * BSTRIDE + hw
        val = tl.full((), float("-inf"), dtype=tl.float32)
        idx = tl.full((), 0, dtype=tl.int32)
        for c in range(K):
            v = tl.load(X + base_in + c).to(tl.float32)
            # torch.argmax keeps first max on ties: replace only on strictly greater
            better = (v > val)
            val = tl.where(better, v, val)
            idx = tl.where(better, tl.full((), c, dtype=tl.int32), idx)

        # sinc(k) = sin(pi*k)/(pi*k) for integer k: sinc(0) = 1.0 and sinc(k) = 0
        # for k >= 1 (sin(pi*k) is an exact multiple of pi in float64, so it is
        # exactly 0 before the divide; the 0/0 at k=0 is special-cased to 1.0).
        # Hence the whole expression reduces to an indicator that the argmax
        # channel is 0.
        s = tl.where(idx == 0, 1.0, 0.0)
        tl.store(OUT + off, s)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, K, H, W = x.shape
        HW = H * W
        N_OUT = B * HW
        out_shape = [B, H, W]
        out = torch.empty(out_shape, dtype=torch.float32, device=x.device)
        CSTRIDE = 1
        BSTRIDE = K * HW
        OUTSTRIDE = HW
        _argmax_sinc_kernel[(256,)](x, out, K, N_OUT, CSTRIDE, BSTRIDE, OUTSTRIDE)
        return out
