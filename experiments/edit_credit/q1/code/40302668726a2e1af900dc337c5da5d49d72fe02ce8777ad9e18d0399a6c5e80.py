import torch
import triton
import triton.language as tl


@triton.jit
def _fmod_kernel(a_ptr, b_ptr, out_ptr, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(a_ptr + offs)
    y = tl.load(b_ptr + offs)
    r = x - y * tl.floor(x / y)
    tl.store(out_ptr + offs, r)


@triton.jit
def _fmod_tile_kernel(a_ptr, b_ptr, out_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs = offs_m[:, None] * N + offs_n[None, :]
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    x = tl.load(a_ptr + offs, mask=mask)
    y = tl.load(b_ptr + offs, mask=mask)
    r = x - y * tl.floor(x / y)
    tl.store(out_ptr + offs, r, mask=mask)


@triton.jit
def _mismatch_kernel(a_ptr, b_ptr, flag_ptr, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(a_ptr + offs)
    r = tl.load(b_ptr + offs)
    tl.store(flag_ptr + offs, (x != r).to(tl.int32))


@triton.jit
def _mismatch_tile_kernel(a_ptr, b_ptr, flag_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs = offs_m[:, None] * N + offs_n[None, :]
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    x = tl.load(a_ptr + offs, mask=mask)
    r = tl.load(b_ptr + offs, mask=mask)
    tl.store(flag_ptr + offs, (x != r).to(tl.int32), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_shape, divisor_shape, result_shape):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.randn(dividend_shape))
        self.divisor = torch.nn.Parameter(torch.randn(divisor_shape))
        self.result = torch.nn.Parameter(torch.randn(result_shape))

    def forward(self, x):
        div = self.dividend
        dv = self.divisor
        res = self.result
        rem = torch.empty_like(div)
        flag = torch.empty(div.shape, device=div.device, dtype=torch.int32)
        numel = div.numel()

        if numel <= 4096:
            BS = 4096
            _fmod_kernel[(1,)](div, dv, rem, BLOCK_SIZE=BS)
            _mismatch_kernel[(1,)](rem, res, flag, BLOCK_SIZE=BS)
        else:
            M, N = div.shape
            BS = 64
            grid = (triton.cdiv(M, BS), triton.cdiv(N, BS))
            _fmod_tile_kernel[grid](div, dv, rem, M, N, BLOCK_SIZE=BS)
            _mismatch_tile_kernel[grid](rem, res, flag, M, N, BLOCK_SIZE=BS)

        total = int(flag.sum().item())
        equal_result = (total == 0)
        return rem, equal_result
