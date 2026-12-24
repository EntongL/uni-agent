import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _addcmul_kernel(y_ptr, o_ptr, N, BLOCK: tl.constexpr):
    # out = y + y*y  (torch.addcmul(y, y, y))
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    step = nprog * BLOCK
    for i in range(pid * BLOCK, N, step):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < N
        y = tl.load(y_ptr + offs, mask=mask)
        tl.store(o_ptr + offs, y + y * y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features, eps, momentum, affine, track_running_stats)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.batch_norm(x)
        out = torch.empty_like(y)
        N = y.numel()
        _addcmul_kernel[(256,)](y, out, N, BLOCK=1024)
        return out
