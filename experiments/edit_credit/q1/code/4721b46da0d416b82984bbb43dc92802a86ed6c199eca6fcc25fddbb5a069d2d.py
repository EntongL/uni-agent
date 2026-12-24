import torch
import triton
import triton.language as tl


@triton.jit
def _rem_neq_kernel(a_ptr, b_ptr, res_ptr, out_ptr, neq_ptr, N, BLOCK_SIZE: tl.constexpr):
    # Multi-program elementwise pass: compute remainder and per-element
    # mismatch flag. No in-kernel reduction (unsupported in this build).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    # torch.remainder(a, b) = a - b * floor(a / b)  (result takes sign of b)
    r = a - b * tl.floor(a / b)
    tl.store(out_ptr + offs, r, mask=mask)
    rv = tl.load(res_ptr + offs, mask=mask)
    neq = tl.where(mask, (r != rv).to(tl.int32), 0)
    tl.store(neq_ptr + offs, neq, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_shape, divisor_shape, result_shape):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.randn(dividend_shape))
        self.divisor = torch.nn.Parameter(torch.randn(divisor_shape))
        self.result = torch.nn.Parameter(torch.randn(result_shape))

    def forward(self, x):
        N = self.dividend.numel()
        x_out = torch.empty_like(self.dividend)
        neq_buf = torch.empty((N,), device=self.dividend.device, dtype=torch.int32)
        BLOCK_SIZE = 256
        num_blocks = triton.cdiv(N, BLOCK_SIZE)
        _rem_neq_kernel[(num_blocks,)](
            self.dividend, self.divisor, self.result,
            x_out, neq_buf, N, BLOCK_SIZE=BLOCK_SIZE,
        )
        # whole-tensor equality: no element differs (shape already matches)
        equal_result = bool(int(neq_buf.max().item()) == 0)
        return x_out, equal_result
