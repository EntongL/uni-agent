import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_l1_flat_kernel(
    x_ptr, t_ptr, acc_ptr,
    N,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    xv = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tv = tl.load(t_ptr + offs, mask=mask, other=0.0)
    d = tl.abs(xv + tv)  # |-x - t| == |x + t|
    part = tl.sum(d.to(tl.float64), axis=0)
    tl.atomic_add(acc_ptr, part)


@triton.jit
def _finalize_kernel(acc_ptr, n64, out_ptr):
    s = tl.load(acc_ptr)
    tl.store(out_ptr, (s / n64).to(tl.float32))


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
        acc = torch.zeros(1, dtype=torch.float64, device=dev)
        _neg_l1_flat_kernel[(grid,)](xf, tf, acc, N, BLOCK=BLOCK)
        out = torch.empty((), dtype=torch.float32, device=dev)
        _finalize_kernel[(1,)](acc, N, out)
        return out.reshape(())


def get_inputs():
    x = torch.randn(64, 128)
    target = torch.randn(64, 128)
    return [x, target]


def get_init_inputs():
    return [128, 128]
