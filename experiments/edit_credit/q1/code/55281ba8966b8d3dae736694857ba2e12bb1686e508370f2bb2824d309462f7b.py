import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(x_ptr, idx_ptr, p_ptr, out_ptr,
                       M, N,
                       BM: tl.constexpr):
    # Faithful reference operator:
    #   g = torch.gather(x, 1, indices)            # (M, NC)
    #   result = g * param_0                        # param_0 (1, N) broadcasts
    # With indices (M, 1) this yields out[m] = x[m, idx[m,0]] * p[idx[m,0]].
    # (param_0's leading 1-broadcast is the reference semantics, not x*s.)
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    rmask = rows < M

    col = tl.load(idx_ptr + rows, mask=rmask, other=0)      # (BM,) gather column
    x = tl.load(x_ptr + rows * N + col, mask=rmask, other=0.0)
    p = tl.load(p_ptr + col, mask=rmask, other=0.0)         # param_0 broadcast over gathered col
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
        NC = indices.shape[1]
        out = torch.empty((M, NC), device=x.device, dtype=x.dtype)
        BM = 32
        grid = (triton.cdiv(M, BM),)
        _gather_mul_kernel[grid](x, indices, p0, out, M, N, BM=BM)
        return out
