import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_div_kernel(A, B, C,
                    M, N, K,
                    stride_ab, stride_am, stride_ak,
                    stride_bb, stride_bk, stride_bn,
                    stride_cb, stride_cm, stride_cn):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    a_base = A + pid_b * stride_ab + pid_m * stride_am
    b_base = B + pid_b * stride_bb + pid_n * stride_bn

    acc = tl.zeros((), dtype=tl.float32)
    for k in range(0, K):
        a = tl.load(a_base + k * stride_ak)
        b = tl.load(b_base + k * stride_bk)
        acc += a * b

    acc = acc / 2.0

    c_ptr = C + pid_b * stride_cb + pid_m * stride_cm + pid_n * stride_cn
    tl.store(c_ptr, tl.reshape(acc, (1,)))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        B, M, K = x1.shape
        N = x2.shape[2]

        c = torch.empty((B, M, N), device=x1.device, dtype=x1.dtype)

        grid = (M, N, B)
        _bmm_div_kernel[grid](
            x1, x2, c,
            M, N, K,
            x1.stride(0), x1.stride(1), x1.stride(2),
            x2.stride(0), x2.stride(1), x2.stride(2),
            c.stride(0), c.stride(1), c.stride(2),
        )
        return c
