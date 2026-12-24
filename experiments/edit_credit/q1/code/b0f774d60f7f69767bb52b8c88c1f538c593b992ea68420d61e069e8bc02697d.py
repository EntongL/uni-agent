import torch
import triton
import triton.language as tl


@triton.jit
def _relu_roll_kernel(x_ptr, out_ptr, M, N, P, Q, shift_p, shift_q,
                       BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # total elements along last two dims
    # grid over M*N*P*Q / BLOCK
    total = M * N * P * Q
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    # decompose flat index into (m, n, p, q)
    q = offs % Q
    p = (offs // Q) % P
    n = (offs // (Q * P)) % N
    m = offs // (Q * P * N)
    # source index for roll: out[m,n,p,q] = relu(x[m,n, (p-shift_p)%P, (q-shift_q)%Q])
    src_p = (p - shift_p) % P
    src_q = (q - shift_q) % Q
    src_off = ((m * N + n) * P + src_p) * Q + src_q
    val = tl.load(x_ptr + src_off, mask=mask, other=0.0)
    val = tl.maximum(val, 0.0)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, shifts):
        super(ModelNew, self).__init__()
        self.shifts = shifts

    def forward(self, x):
        out = torch.empty_like(x)
        M, N, P, Q = x.shape
        shift_p, shift_q = self.shifts
        BLOCK = 1024
        total = M * N * P * Q
        grid = (triton.cdiv(total, BLOCK),)
        _relu_roll_kernel[grid](
            x, out, M, N, P, Q, shift_p, shift_q,
            BLOCK=BLOCK,
        )
        return out
