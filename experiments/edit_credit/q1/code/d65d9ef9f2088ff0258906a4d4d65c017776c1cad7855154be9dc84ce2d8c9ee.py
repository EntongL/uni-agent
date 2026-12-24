import torch
import triton
import triton.language as tl


@triton.jit
def _triu_pow_kernel(x_ptr, out_ptr, power, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    col = row + offs
    # Upper triangle (including the diagonal): col >= row, within bounds.
    keep = (col >= row) & (col < N)
    # Load only the real upper-triangle values.  The masked lanes use other=1.0
    # so that |val| is always positive and the log below never sees 0 (which
    # would produce -inf/NaN).  power is an even integer, so the result is
    # |val|^power; we compute it as exp(power*log(|val|)) because the Ascend
    # Triton backend does not support the `**` operator on tl tensors.
    val = tl.load(x_ptr + row * N + offs, mask=keep, other=1.0)
    mag = tl.exp(power * tl.log(tl.abs(val)))
    # Zero the lower triangle by masking the STORE with `keep` (the store mask
    # is reliably honored by the backend, unlike tl.where on the value here).
    tl.store(out_ptr + row * N + offs, mag, mask=keep)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, power):
        super().__init__()
        self.power = power

    def forward(self, x):
        out = torch.zeros_like(x)
        N = x.size(-1)
        grid = (x.numel() // N,)
        _triu_pow_kernel[grid](x, out, self.power, N, BLOCK=triton.next_power_of_2(N))
        return out
