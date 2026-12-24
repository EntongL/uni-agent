import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator:
#   x: (B, 1, H, W) float
#   out = torch.all(x, dim=1, keepdim=True)   -> bool (B, 1, H, W)
#   out = Identity(out)
# dim=1 has size 1, so all-over-that-single-element == truthiness of each element.
# out[b, 0, h, w] = (x[b, 0, h, w] != 0), dtype bool.
# Output logical shape == input logical shape (B, 1, H, W).


@triton.jit
def _all_dim1_kernel(
    x_ptr,
    out_ptr,
    N_elem,          # total number of logical elements B*1*H*W
    NEEL,            # elements per output element along reduced region == 1 here
    BLOCK_SIZE: tl.constexpr,
):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N_elem
    # elementwise logical AND over dim=1 (size 1) == truthiness of the element
    val = tl.load(x_ptr + offs, mask=mask, other=0.0)
    res = (val != 0)
    tl.store(out_ptr + offs, res.to(tl.uint8), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.identity = nn.Identity(input_dim)
        self._input_dim = input_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x2 = x.contiguous()
        shape = x2.shape
        n_dim = x2.dim()
        # dim=1 size must be 1 for torch.all(dim=1) semantics to equal truthiness.
        B = shape[0]
        D1 = shape[1] if n_dim >= 2 else 1
        H = shape[2] if n_dim >= 3 else 1
        W = shape[3] if n_dim >= 4 else 1

        numel_out = B * H * W  # logical reduced region per row over dim=1 size D1
        # We reduce over dim=1 (size D1). Output has shape (B, 1, H, W) with keepdim.
        # For D1==1 it's elementwise truthiness reshaped; general case: out[b,h,w] = all over d.

        out_bool = torch.empty((B, 1, H, W), dtype=torch.bool, device=x2.device)
        out_u8 = out_bool.view(torch.uint8)

        if D1 == 1:
            # fast path: out[b,0,h,w] = x[b,0,h,w] != 0, contiguous mapping identical
            flat_x = x2.view(-1)
            # output contiguous layout (B,1,H,W) equals input (B,1,H,W) layout since dim1=1
            flat_out = out_u8.view(-1)
            N_elem = flat_x.numel()
            BLOCK_SIZE = 1024
            grid = (triton.cdiv(N_elem, BLOCK_SIZE),)
            _all_dim1_kernel[grid](flat_x, flat_out, N_elem, 1, BLOCK_SIZE=BLOCK_SIZE)
            return self.identity(out_bool)

        # General fallback for D1 > 1: reduce dim=1 over contiguous D1 chunk.
        # input (B, D1, H, W): element (b,d,h,w) offset = ((b*D1 + d)*H + h)*W + w
        # output (B,1,H,W): element (b,h,w) -> contiguous idx (b*H + h)*W + w
        # For each output (b,h,w): AND over d of x[b,d,h,w].
        # Reduce loop kernel: each program handles one output elem, loops over D1.
        N_out = numel_out  # B*H*W
        HW = H * W
        BLOCK_OUT = 128
        grid = (triton.cdiv(N_out, BLOCK_OUT),)
        _all_dim1_general[grid](
            x2.view(torch.float32) if x2.dtype != torch.float32 else x2,
            out_u8,
            B, HW, D1,
            BLOCK_OUT,
        )
        return self.identity(out_bool)


@triton.jit
def _all_dim1_general(
    x_ptr,   # (B, D1, H, W) contiguous, float32 view
    out_ptr,  # (B*H*W,) uint8 contiguous
    B, HW, D1,
    BLOCK_OUT: tl.constexpr,
):
    o0 = tl.program_id(0) * BLOCK_OUT
    offs = o0 + tl.arange(0, BLOCK_OUT)
    mask = offs < (B * HW)
    b = offs // HW
    hw = offs % HW
    # iterate over d in dim=1
    acc = tl.full((BLOCK_OUT,), 1, tl.int1)
    for d in tl.range(0, D1):
        src_off = ((b * D1 + d) * HW + hw)
        v = tl.load(x_ptr + src_off, mask=mask, other=1.0)
        acc = acc & (v != 0)
    tl.store(out_ptr + offs, acc.to(tl.uint8), mask=mask)
