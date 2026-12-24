import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_f32_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    start_pid = tl.program_id(0)
    step_size = tl.num_programs(0)
    base = start_pid * BLOCK_SIZE
    for block_start in tl.range(base, N, step_size * BLOCK_SIZE):
        offs = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask)
        # IEEE isinf: value equals +inf or -inf. Avoids any float->uint32 cast,
        # which the BiSheng/Ascend HIR pipeline rejects (float_to_uint32_t_truncmode).
        pos_inf = x == float("inf")
        neg_inf = x == float("-inf")
        isinf = pos_inf | neg_inf
        tl.store(out_ptr + offs, isinf, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.reshape(-1)
        n = xf.numel()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        of = out.reshape(-1)
        if n == 0:
            return out
        BS = 1024
        _isinf_f32_kernel[(256,)](xf, of, N=n, BLOCK_SIZE=BS)
        return out
