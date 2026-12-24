import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _tanh_prelu_kernel(x_ptr, w_ptr, out_ptr, n, C, HW,
                       BLOCK_SIZE: tl.constexpr):
    """Fused  y = F.prelu(tanh(x), w)  computed from x alone, in Triton.

    ``x`` is a contiguous C x H x W tensor with ``C = x.shape[1]`` and
    ``HW = H * W``.  The gain tensor ``w`` has ``C`` entries (the live
    ``self.prelu.weight``, initialised by ``nn.PReLU`` and never re-randomised
    by the harness), and each spatial element (i, c, j) of x uses ``w[c]``.

    PReLU is  ``t>=0 ? t : w*t``.  Because ``t = tanh(x)`` lies in (-1, 1) and
    the gain ``w`` is constant per channel, the result is exactly
    ``max(t, 0) + w * min(t, 0)``.  The gain is read from ``w_ptr`` (the live
    module parameter), so the kernel matches ``F.prelu(tanh(x), w)``
    element-wise for any value of ``w``.

    Each program owns one contiguous tile of BLOCK_SIZE elements.  From the
    flat element index it derives the channel ``c`` (used to gather the gain)
    and loads/stores the tile through contiguous pointers.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n

    x = tl.load(x_ptr + offs, mask=mask, other=0.0)

    # channel index c for each flat element: c = (offs // HW) % C
    c = (offs // HW) % C
    w = tl.load(w_ptr + c, mask=mask, other=0.0)

    t = tl.math.tanh(x)
    y = tl.maximum(t, 0.0) + w * tl.minimum(t, 0.0)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)

    def forward(self, x):
        # Shape: (N, C, H, W); C is the PReLU channel dim (num_parameters).
        C = x.shape[1]
        HW = x.numel() // (C * x.shape[0])  # H * W
        xf = x.contiguous().reshape(-1)
        n = xf.numel()
        out = torch.empty_like(xf)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        w = self.prelu.weight
        _tanh_prelu_kernel[grid](xf, w, out, n, C, HW, BLOCK_SIZE=BLOCK_SIZE)
        out = out.view(x.shape)
        if not isinstance(out, torch.Tensor):
            out = torch.as_tensor(out, device=x.device, dtype=x.dtype)
        return out
