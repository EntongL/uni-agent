import torch
import triton
import triton.language as tl


@triton.jit
def _sinc_kernel(vxp, outp, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    for i in range(0, tl.cdiv(N, num * BLOCK_SIZE)):
        offs = i * (num * BLOCK_SIZE) + pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        d = tl.load(vxp + offs, mask=mask)
        px = 3.14159265358979323846264338327950288419716939937510582097494459230 * d
        val = tl.sin(px) / px
        val = tl.where(d == 0, 1.0, val)
        tl.store(outp + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        N = x.numel()
        dev = x.device

        dists = torch.dist(x, y)  # exact fp32 vector distance, shape [N]
        vals = torch.empty(N, device=dev, dtype=torch.float32)
        BLOCK_SIZE = 128
        nprog = 256
        _sinc_kernel[(nprog,)](dists, vals, N, BLOCK_SIZE=BLOCK_SIZE)
        result = vals.mean()
        return result
