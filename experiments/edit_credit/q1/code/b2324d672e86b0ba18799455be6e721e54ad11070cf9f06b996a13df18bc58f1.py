import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(x_ptr, idx_ptr, p_ptr, out_ptr,
                       M, N,
                       BM: tl.constexpr):
    # Reference operator, elementwise in Triton:
    #   g      = torch.gather(x, 1, indices)        # indices (M, 1) -> g (M, 1)
    #   result = g * param_0                        # param_0 (1, N) broadcasts -> (M, 1)
    # out[m] = x[m, idx[m]] * param_0[idx[m]]
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    rmask = rows < M

    col = tl.load(idx_ptr + rows, mask=rmask, other=0)
    x = tl.load(x_ptr + rows * N + col, mask=rmask, other=0.0)
    p = tl.load(p_ptr + col, mask=rmask, other=0.0)
    res = x * p

    tl.store(out_ptr + rows, res, mask=rmask)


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
        out = torch.empty((M, 1), device=x.device, dtype=x.dtype)
        BM = 32
        grid = (triton.cdiv(M, BM),)
        _gather_mul_kernel[grid](x, indices, p0, out, M, N, BM=BM)
        return out
