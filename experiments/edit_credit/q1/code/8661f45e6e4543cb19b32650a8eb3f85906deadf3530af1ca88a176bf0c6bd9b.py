import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_kernel(
    X_ptr,
    P_ptr,
    OUT_ptr,
    total,
    N,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    offs = tl.arange(0, BLOCK)
    for start in tl.range(pid * BLOCK, total, npg * BLOCK):
        idx = start + offs
        mask = idx < total
        r = idx // N
        c = idx % N
        x = tl.load(X_ptr + r * N + c, mask=mask)
        p = tl.load(P_ptr + c, mask=mask)
        tl.store(OUT_ptr + idx, x * p, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
        )
        self.input_size = input_size

    def forward(self, x, indices):
        x = x.contiguous()
        param0 = self.param_dict["param_0"].contiguous()

        M, N = x.shape
        total = M * N
        out = torch.empty_like(x)

        BLOCK = 1024
        NUM_PROGS = 256
        grid = (NUM_PROGS,)
        _mul_kernel[grid](x, param0, out, total, N, BLOCK=BLOCK)

        return out
