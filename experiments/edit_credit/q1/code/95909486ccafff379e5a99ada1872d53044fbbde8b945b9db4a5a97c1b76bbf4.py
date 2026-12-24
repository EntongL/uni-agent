import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_l1_mean_kernel(x_ptr, t_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # Single-launch reduction of the reference operator
    #     loss = F.l1_loss(-x, target) = mean_i |(-x_i) - t_i| = mean_i |x_i + t_i|
    # Every element's magnitude |x_i + t_i| is loaded and accumulated on device.
    # A fixed grid of 256 programs, each looping strided tiles via
    # tl.num_programs(0), block-reduces its partial sum and atomically adds the
    # normalised partial (partial / N) so out[0] converges to the mean with no
    # second kernel launch.
    npids = tl.num_programs(0)
    pid = tl.program_id(0)
    acc = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    for base in range(pid * BLOCK, N, npids * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < N
        xv = tl.load(x_ptr + offs, mask=mask, other=0.0)
        tv = tl.load(t_ptr + offs, mask=mask, other=0.0)
        d = tl.abs(xv + tv)  # |-x - t| == |x + t|
        acc += d
    part = tl.sum(acc, axis=0)
    tl.atomic_add(out_ptr, part / N)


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
        out = torch.zeros(1, dtype=torch.float32, device=dev)
        _neg_l1_mean_kernel[(256,)](xf, tf, out, N, BLOCK=BLOCK)
        return out.reshape(())


def get_inputs():
    x = torch.randn(64, 128)
    target = torch.randn(64, 128)
    return [x, target]


def get_init_inputs():
    return [128, 128]
