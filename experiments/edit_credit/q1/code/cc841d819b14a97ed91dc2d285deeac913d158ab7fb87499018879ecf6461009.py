import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(X, OUT, K, M):
    # Fixed grid of NUM_PROG programs; each loops over a tile of output rows.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    tile = (M + nprog - 1) // nprog
    start = pid * tile
    end = start + tile
    if end > M:
        end = M
    for off in range(start, end):
        # flat output element index in [0, M).  Its K channel values are
        # contiguous at flat offset off*K + c (dim-1 stride 1), so argmax over
        # that row yields a channel index idx in [0, K).
        row_base = off * K
        val = tl.full((), float("-inf"), dtype=tl.float32)
        idx = tl.full((), 0, dtype=tl.int32)
        for c in range(K):
            v = tl.load(X + row_base + c).to(tl.float32)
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
        tl.store(OUT + off * K, s)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        K = x.shape[1]
        M = x.numel() // K
        out = torch.empty_like(x)
        _argmax_sinc_kernel[(256,)](x, out, K, M)
        return out
