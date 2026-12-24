import torch
import triton
import triton.language as tl


@triton.jit
def _row_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    c0 = tl.maximum(r, 0)
    c = c0 + tl.arange(0, BLOCK_N)
    sel = (c < N) & (c >= r)
    val = tl.load(x_ptr + r * N + c, mask=sel, other=0.0)
    within = c - c0
    tl.store(out_ptr + r * N + within, val, mask=sel)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, N = x.shape
        x2 = x.contiguous()
        buf = torch.empty(M * N, dtype=x.dtype, device=x.device)
        _row_kernel[(M,)](x2, buf, N, BLOCK_N=triton.next_power_of_2(N))
        lens = (N - torch.arange(M, dtype=torch.int64, device=x.device)).clamp(min=0)
        return [buf[r * N: r * N + L] for r, L in enumerate(lens.tolist())]
