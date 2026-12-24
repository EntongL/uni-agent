import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(x_ptr, idx_ptr, p_ptr, out_ptr,
                       M, N, NC,
                       BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    rmask = rows < M
    c = tl.arange(0, BN)
    cmask = c < NC
    mask2d = rmask[:, None] & cmask[None, :]
    col = tl.load(idx_ptr + rows[:, None] * NC + c[None, :],
                  mask=mask2d, other=0)
    x = tl.load(x_ptr + rows[:, None] * N + col, mask=mask2d, other=0.0)
    # p_ptr is param_0.view(1,-1)[indices] -> (M, NC); multiply the gathered value
    p = tl.load(p_ptr + rows[:, None] * NC + c[None, :], mask=mask2d, other=0.0)
    res = x * p
    tl.store(out_ptr + rows[:, None] * NC + c[None, :], res, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
        )
        self.input_size = input_size

    def forward(self, x, indices):
        x = x.contiguous()
        indices = indices.contiguous()
        p0 = self.param_dict["param_0"]
        M, N = x.shape
        NC = indices.shape[1]
        p_gathered = p0.view(1, -1)[indices]  # (M, NC)
        out = torch.empty((M, NC), device=x.device, dtype=x.dtype)
        BM = 32
        BN = max(16, triton.next_power_of_2(NC))
        grid = (triton.cdiv(M, BM),)
        _gather_mul_kernel[grid](x, indices, p_gathered, out, M, N, NC, BM=BM, BN=BN)
        return out
