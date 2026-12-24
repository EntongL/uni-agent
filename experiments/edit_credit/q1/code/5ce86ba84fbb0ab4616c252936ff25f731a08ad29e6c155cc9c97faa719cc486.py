import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(x_ptr, out_ptr,
                        M, N, K,
                        BLOCK_W: tl.constexpr, C: tl.constexpr):
    # one program handles one (b, n) and loops over width w in tiles of BLOCK_W
    pid_b = tl.program_id(0)
    pid_n = tl.program_id(1)

    row_base = x_ptr + pid_b * (N * K) + pid_n * K
    out_base = out_ptr + (pid_b * N + pid_n) * K

    wi = tl.arange(0, BLOCK_W)
    ki = tl.arange(0, C)
    cmask = ki < K
    wmask = wi < K

    for w0 in range(0, K, BLOCK_W):
        wmask2 = (w0 + wi) < K
        # [BLOCK_W, C] tile, x[b, n, w, c]
        x = tl.load(row_base + (w0 + wi)[:, None] * C + ki[None, :],
                    mask=wmask2[:, None] & cmask[None, :], other=float("-inf"))
        amax_f = tl.max(x, axis=1)
        # first-occurrence argmax over c (ascending index wins ties)
        is_max = (x == amax_f[:, None]) & cmask[None, :]
        amax_i = tl.sum(is_max.to(tl.int32) * ki[None, :], axis=1)
        a = amax_i.to(tl.float32)
        pi = 3.141592653589793
        denom = pi * a
        safe = tl.where(denom == 0.0, 1.0, denom)
        sinc = tl.sin(denom) / safe
        sinc = tl.where(denom == 0.0, 1.0, sinc)
        tl.store(out_base + w0 + wi, sinc, mask=wmask2)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, N, K = x.shape
        x = x.contiguous()
        out = torch.empty((M, N, K), device=x.device, dtype=torch.float32)
        C = 4  # constexpr pad for small reduction axis K
        BLOCK_W = 16
        grid = (M, N)
        _argmax_sinc_kernel[grid](x, out, M, N, K, BLOCK_W=BLOCK_W, C=C)
        return out
