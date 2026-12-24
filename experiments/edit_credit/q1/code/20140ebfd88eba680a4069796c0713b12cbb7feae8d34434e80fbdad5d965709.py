import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_kl_kernel(x_ptr, target_ptr, result_ptr, M, N, BLOCK: tl.constexpr):
    total = M * N
    num_tiles = tl.cdiv(total, BLOCK)
    for tile_id in range(tl.program_id(0), num_tiles, tl.num_programs(0)):
        offs = tile_id * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        t = tl.load(target_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        silu_x = x * tl.sigmoid(x)
        t_safe = tl.where(t > 0, t, 1.0)
        log_t = tl.log(t_safe)
        elem = t * (log_t - silu_x)
        s = tl.sum(elem, axis=0)
        tl.atomic_add(result_ptr, s / M)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        M, N = x.shape
        total = M * N
        result = torch.zeros(1, device=x.device, dtype=torch.float32)
        _silu_kl_kernel[(256,)](x, target, result, M, N, BLOCK=1024)
        return result[0].to(x.dtype)
