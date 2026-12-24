import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _l1_absdiff_kernel(x_ptr, t_ptr, out_ptr, n_elem, NPROG, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    acc = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for start in range(pid * BLOCK_SIZE, n_elem, NPROG * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elem
        x = tl.load(x_ptr + offs, mask=mask)
        t = tl.load(t_ptr + offs, mask=mask)
        # x = neg(x); loss = mean(|neg(x) - target|) = mean(|x + target|)
        diff = tl.abs(x + t)
        acc += tl.sum(diff, 0)
    tl.atomic_add(out_ptr, acc)


class ModelNew(nn.Module):
    def __init__(self, input_size, target_size):
        super().__init__()
        self.input_size = input_size
        self.target_size = target_size

    def forward(self, x, target):
        xf = x.reshape(-1)
        tf = target.reshape(-1)
        n_elem = xf.numel()
        BLOCK_SIZE = 1024
        NPROG = 256
        out = torch.zeros((), device=x.device, dtype=xf.dtype)
        _l1_absdiff_kernel[(NPROG,)](xf, tf, out, n_elem, NPROG, BLOCK_SIZE=BLOCK_SIZE)
        loss = out / n_elem
        return loss
