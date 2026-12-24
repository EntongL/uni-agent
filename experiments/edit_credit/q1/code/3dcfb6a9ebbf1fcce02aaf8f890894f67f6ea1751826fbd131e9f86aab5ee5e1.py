import torch
import triton
import triton.language as tl


def _sinc_table(C, device):
    # sinc(label) exactly as torch computes it: fp64 sinc -> fp32 (matches reference).
    t = torch.arange(C, dtype=torch.float64, device=device)
    st = torch.sinc(t)
    return st.to(torch.float32).contiguous()


@triton.jit
def _argmax_sinc_kernel(X, Out, St,
                        HW,
                        N,
                        NTILE,
                        BLOCK_SIZE: tl.constexpr,
                        NUM_C: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    for t in tl.range(pid, NTILE, nprog):
        f0 = t * BLOCK_SIZE
        offs = tl.arange(0, BLOCK_SIZE)
        f = f0 + offs
        b = f // HW
        hw = f - b * HW
        row0 = b * HW + hw
        mask = f < N

        max_v = tl.full((), float('-inf'), tl.float32)
        max_i = tl.zeros((), tl.int32)
        for c in tl.static_range(NUM_C):
            x = tl.load(X + row0 + offs + c * HW, mask=mask, other=float('-inf'))
            is_new_max = (x > max_v) & mask
            max_v = tl.where(is_new_max, x, max_v)
            max_i = tl.where(is_new_max, c, max_i)

        s = tl.load(St + max_i)
        tl.store(Out + row0 + offs, s, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        HW = H * W
        N = B * HW
        out = torch.empty((B, H, W), dtype=x.dtype, device=x.device)
        St = _sinc_table(C, x.device)
        BLOCK_SIZE = 256
        NTILE = triton.cdiv(N, BLOCK_SIZE)
        grid = (256,)
        _argmax_sinc_kernel[grid](x, out, St, HW, N, NTILE,
                                  BLOCK_SIZE=BLOCK_SIZE, NUM_C=C)
        return out


if __name__ == "__main__":
    m = ModelNew()
    x = torch.randn(16, 3, 256, 256)
    print(m(x).shape)
