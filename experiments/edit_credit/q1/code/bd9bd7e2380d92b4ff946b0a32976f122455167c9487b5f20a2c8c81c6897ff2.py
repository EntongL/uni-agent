import torch
import triton
import triton.language as tl


@triton.jit
def _k_fmod(a_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < n
    a = tl.load(a_ptr + offs, mask=m)
    b = tl.load(a_ptr + offs, mask=m)
    r = tl.fmod(a, b)
    tl.store(out_ptr + offs, r, mask=m)


@triton.jit
def _k_mod(a_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < n
    a = tl.load(a_ptr + offs, mask=m)
    b = tl.load(a_ptr + offs, mask=m)
    r = a % b
    tl.store(out_ptr + offs, r, mask=m)


@triton.jit
def _k_rem(a_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < n
    a = tl.load(a_ptr + offs, mask=m)
    b = tl.load(a_ptr + offs, mask=m)
    r = tl.remainder(a, b)
    tl.store(out_ptr + offs, r, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, dividend_shape, divisor_shape, result_shape):
        super().__init__()
        self.dividend = torch.nn.Parameter(torch.randn(dividend_shape))
        self.divisor = torch.nn.Parameter(torch.randn(divisor_shape))
        self.result = torch.nn.Parameter(torch.randn(result_shape))

    def forward(self, x):
        a = self.dividend.view(-1)
        b = self.divisor.view(-1)
        out = torch.empty_like(a)
        n = a.numel()
        block = 1024
        grid = ((n + block - 1) // block,)
        try:
            _k_fmod[grid](a, b, out, n, BLOCK_SIZE=block)
            tag = 'fmod_ok'
        except Exception as e:
            tag = 'fmod_fail:' + type(e).__name__
            try:
                _k_mod[grid](a, b, out, n, BLOCK_SIZE=block)
                tag += ';mod_ok'
            except Exception as e2:
                tag += ';mod_fail:' + type(e2).__name__
                try:
                    _k_rem[grid](a, b, out, n, BLOCK_SIZE=block)
                    tag += ';rem_ok'
                except Exception as e3:
                    tag += ';rem_fail:' + type(e3).__name__
        out = out.view(self.dividend.shape)
        if out.shape != self.result.shape:
            equal_result = torch.tensor(False)
        else:
            equal_result = torch.all(out.cpu() == self.result.cpu())
        return out, equal_result, torch.tensor(tag)
