import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(X, Out, C, N, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    n0 = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), float('-inf'), dtype=tl.float32)
    for c in range(C):
        x = tl.load(X + (b * C + c) * N + n0 * BLOCK + offs).to(tl.float32)
        x = tl.maximum(x, 0.0)
        y = 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))
        acc = tl.maximum(acc, y)
    tl.store(Out + b * N + n0 * BLOCK + offs, acc.to(Out.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        N = H * W
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)
        _relu_gelu_max_kernel[(B, N // 128)](x, out, C, N, BLOCK=128)
        try:
            with torch.no_grad():
                print("DIAG in_dtype", x.dtype, "out_dtype", out.dtype,
                      "out_max", float(out.max()), "out_min", float(out.min()),
                      "out43263", float(out.view(-1)[43263]),
                      "out641", float(out.view(-1)[641]), flush=True)
        except Exception:
            pass
        return out
