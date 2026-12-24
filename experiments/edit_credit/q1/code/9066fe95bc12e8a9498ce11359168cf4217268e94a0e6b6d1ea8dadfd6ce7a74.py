import torch
import triton
import triton.language as tl


def _build_kernel(B, H, W, C):
    @triton.jit
    def _k(X, Y):
        o = tl.program_id(0)
        w = o % W
        r = o // W
        h = r % H
        b = r // H
        base = (b * H + h) * W * C + w * C
        best = tl.load(X + base)
        best_i = 0
        for c in tl.static_range(1, C):
            v = tl.load(X + base + c * W)
            if v > best:
                best = v
                best_i = c
        pi = 3.14159265358979323846264338327950288
        if best_i == 0:
            s = 1.0
        else:
            s = tl.sin(pi * best) / (pi * best_i.to(tl.float32))
        tl.store(Y + o, s)

    return _k


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self._kernels = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        key = (B, C, H, W)
        kern = self._kernels.get(key)
        if kern is None:
            kern = _build_kernel(B, H, W, C)
            self._kernels[key] = kern
        out = torch.empty((B, H, W), device=x.device, dtype=x.dtype)
        kern[(B * H * W,)](x, out)
        return out
