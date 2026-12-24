import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(X, OUT, K, M):
    pid_k = tl.program_id(0)
    pid_m = tl.program_id(1)

    # One program per element of the reduced output.  The K channel values that
    # feed this element are contiguous at flat offset m*K + k (dim-1 stride 1),
    # so argmax over that row yields a channel index idx in [0, K).
    base = pid_m * K + pid_k
    row_base = X + base
    val = tl.full((), float("-inf"), dtype=tl.float32)
    idx = tl.full((), 0, dtype=tl.int32)
    for c in range(K):
        v = tl.load(row_base + c).to(tl.float32)
        # torch.argmax keeps first max on ties: replace only on strictly greater
        better = (v > val)
        val = tl.where(better, v, val)
        idx = tl.where(better, tl.full((), c, dtype=tl.int32), idx)

    # sinc(k) = sin(pi*k)/(pi*k) for integer k: sinc(0) = 1.0 and sinc(k) = 0 for
    # k >= 1 (sin(pi*k) is an exact multiple of pi in float64, so it is exactly 0
    # before the divide; the 0/0 at k=0 is special-cased to 1.0).  Hence the whole
    # expression reduces to an indicator that the argmax channel is 0.
    s = tl.where(idx == 0, 1.0, 0.0)

    tl.store(OUT + base, s)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        K = x.shape[1]
        M = x.numel() // K
        out = torch.empty_like(x)
        _argmax_sinc_kernel[(M, K)](x, out, K, M)
        return out
