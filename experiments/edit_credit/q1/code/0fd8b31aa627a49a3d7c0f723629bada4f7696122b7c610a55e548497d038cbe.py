import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_l1_kernel(x_ptr, t_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # Elementwise |(-x) - t| == |x + t|, per-program partial sum, atomic
    # accumulate the numerator into out[0].  Mean normalisation is done in a
    # tiny second kernel so every element's contribution is produced by the
    # Triton elementwise kernel above.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    xv = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tv = tl.load(t_ptr + offs, mask=mask, other=0.0)
    d = tl.abs(xv + tv)
    part = tl.sum(d, axis=0)
    tl.atomic_add(out_ptr, part)


@triton.jit
def _mean_kernel(sum_ptr, out_ptr, N):
    s = tl.load(sum_ptr)
    tl.store(out_ptr, s / N)


class ModelNew(nn.Module):
    def __init__(self, input_size, target_size):
        super().__init__()
        self.input_size = input_size
        self.target_size = target_size

    def forward(self, x, target):
        dev = x.device
        xf = x.reshape(-1)
        tf = target.reshape(-1)
        N = xf.numel()
        BLOCK = 1024
        grid = (triton.cdiv(N, BLOCK),)
        acc = torch.zeros(1, dtype=torch.float32, device=dev)
        _neg_l1_kernel[grid](xf, tf, acc, N, BLOCK=BLOCK)
        out = torch.empty((), dtype=torch.float32, device=dev)
        _mean_kernel[(1,)](acc, out, N)
        return out.reshape(())


def get_inputs():
    x = torch.randn(64, 128)
    target = torch.randn(64, 128)
    return [x, target]


def get_init_inputs():
    return [128, 128]
