import torch
import triton
import triton.language as tl


@triton.jit
def _add_one_kernel(
    src_ptr,
    out_ptr,
    N: tl.constexpr,
    GRID: tl.constexpr,
    offset: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Contiguous elementwise copy + 1 into an output block:
    # out[offset + i] = src[i] + 1
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    val = tl.load(src_ptr + offs, mask=mask, other=0.0) + 1.0
    tl.store(out_ptr + offset + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor1_shape, tensor2_shape, dim):
        super().__init__()
        self.tensor1 = torch.nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = torch.nn.Parameter(torch.randn(tensor2_shape))
        self.dim = dim

    def forward(self, x):
        dim = self.dim
        x = x.contiguous()
        t1 = self.tensor1.contiguous()
        t2 = self.tensor2.contiguous()

        S = 3
        out_shape = list(x.shape)
        out_shape.insert(dim, S)
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        N = x.numel()
        # For dim=0, output block s is the contiguous slice [s*pre, (s+1)*pre)
        # and equals source_s + 1 where source_s = [x, t1, t2][s].
        pre = N // S

        BLOCK = 1024
        GRID = 256

        for s, src in enumerate((x, t1, t2)):
            _add_one_kernel[(GRID,)](
                src, out,
                N=N,
                GRID=GRID,
                offset=s * pre,
                BLOCK=BLOCK,
            )
        return out
