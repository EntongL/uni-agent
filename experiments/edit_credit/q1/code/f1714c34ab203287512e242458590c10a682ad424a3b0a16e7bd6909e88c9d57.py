import torch
import triton
import triton.language as tl


@triton.jit
def _logical_not_fmod_kernel(
    SRC_I8,        # int8 contiguous byte view of the bool input (values 0/1)
    OUT,           # fp32 contiguous output, numel == N
    N,             # total element count
    mod_value,     # python float scalar (reference self.mod_value)
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < N
    # b in {0,1}; logical_not(x) is 1 where x was False(0) and 0 where x was True(1).
    b = tl.load(SRC_I8 + offs, mask=m, other=0)
    lnf = (1 - b).to(tl.float32)          # logical_not materialised as fp32 {0,1}
    r = tl.fmod(lnf, mod_value)           # fp32 fmod; operand is fp32, never DT_BOOL
    tl.store(OUT + offs, r, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mod_value: float):
        super(ModelNew, self).__init__()
        self.mod_value = float(mod_value)
        self.input_tensor = torch.nn.Parameter(torch.FloatTensor(input_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xc = x.contiguous()
        N = xc.numel()
        shape = xc.shape
        out = torch.empty((N,), dtype=torch.float32, device=x.device)
        if N == 0:
            return out.view(shape)
        # Route the bool bits through an integer byte dtype so no DT_BOOL tensor is
        # ever the operand of an NPU elementwise op in this candidate's own path.
        src_i8 = xc.view(-1).view(torch.uint8).to(torch.int8).contiguous()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _logical_not_fmod_kernel[grid](
            src_i8, out, N, self.mod_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.view(shape)
