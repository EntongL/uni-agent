import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(X, OUT, C, N):
    pid_c = tl.program_id(0)
    pid_n = tl.program_id(1)
    x_ptr = X + pid_c * N + pid_n
    out_ptr = OUT + pid_c * N + pid_n

    # per-thread scalar best value and best index for the channel
    best_val = tl.full((), float("-inf"), dtype=tl.float32)
    best_idx = tl.full((), 0, dtype=tl.int32)

    for c in range(C):
        val = tl.load(x_ptr + c * N).to(tl.float32)
        # torch.argmax keeps first max on ties: replace only on strictly greater
        better = (val > best_val)
        best_val = tl.where(better, val, best_val)
        best_idx = tl.where(better, tl.full((), c, dtype=tl.int32), best_idx)

    # sinc(k) = sin(pi*k)/(pi*k) for integer k: sinc(0) = 1.0 and sinc(k) = 0 for
    # k >= 1 (sin(pi*k) is an exact multiple of pi in float64, so it is exactly 0
    # before the divide; the 0/0 at k=0 is special-cased to 1.0).  Hence the whole
    # expression reduces to an indicator that the argmax channel is 0.
    s = tl.where(best_idx == 0, 1.0, 0.0)
    tl.store(out_ptr, s)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        C, N = x.shape
        out = torch.empty((C, N), dtype=torch.float32, device=x.device)
        _argmax_sinc_kernel[(C, N)](x, out, C, N)
        return out
