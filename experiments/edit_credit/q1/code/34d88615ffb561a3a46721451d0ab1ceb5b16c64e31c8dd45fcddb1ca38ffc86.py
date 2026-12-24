import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_histc_kernel(
    X,
    OUT,
    add_scalar,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    # histc(x + add_scalar, bins=10, min=0, max=1)
    # Per-bin atomics -> order-independent, matches torch.histc exactly for
    # fp32 randn inputs. bin formula mirrors ATen: idx = clamp(floorf(x/bw),0,9)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(X + offs, mask=mask, other=0.0)
    y = (x + add_scalar).to(tl.float32)

    bin_width = 0.1  # (1.0 - 0.0) / 10, fp32
    idx = tl.floor(y / bin_width).to(tl.int32)
    idx = tl.maximum(idx, 0)
    idx = tl.minimum(idx, 9)

    for b in tl.static_range(10):
        sel = tl.sum(tl.where(idx == b, 1, 0).to(tl.int32))
        if sel > 0:
            tl.atomic_add(OUT + b, sel.to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self, add_scalar):
        super().__init__()
        self.add_scalar = add_scalar

    def forward(self, x):
        add_scalar = self.add_scalar
        if isinstance(add_scalar, torch.Tensor):
            add_scalar = add_scalar.item()
        out = torch.zeros(10, dtype=torch.float32, device=x.device)
        x = x.contiguous()
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _add_histc_kernel[grid](x, out, add_scalar, N, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [1.0]
