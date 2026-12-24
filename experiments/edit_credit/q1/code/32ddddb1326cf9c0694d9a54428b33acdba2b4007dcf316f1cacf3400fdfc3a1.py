import torch
import triton
import triton.language as tl


@triton.jit
def _polar_reduce_any_kernel(X, OUT, K, OUT_N, REDUCE_DIM, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    anyflag = 0
    for start in tl.range(0, K, BLOCK_K):
        kk = start + offs
        kmask = kk < K
        if REDUCE_DIM == 1:
            ptrs = X + pid * K + kk
        else:
            ptrs = X + kk * OUT_N + pid
        vals = tl.load(ptrs, mask=kmask, other=0.0)
        anyflag += tl.sum((vals != 0).to(tl.int32))
    anyflag = anyflag > 0
    r = tl.where(anyflag, 1.0, 0.0)
    theta = r
    real = r * tl.cos(theta)
    imag = r * tl.sin(theta)
    cval = tl.complex(real, imag)
    tl.store(OUT + pid, cval)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, tensor_size):
        super().__init__()
        self.input_size = input_size
        self.tensor_size = tensor_size

    def forward(self, x):
        x = x.contiguous()
        shp = list(x.shape)
        rd = self.input_size
        if rd == 1:
            OUTN = shp[0]
            K = shp[1]
        else:
            OUTN = shp[1]
            K = shp[0]
        out = torch.empty(OUTN, dtype=torch.cfloat, device=x.device)

        BLOCK_K = max(16, triton.next_power_of_2(K))
        if BLOCK_K > 4096:
            BLOCK_K = 4096

        grid = (OUTN,)
        _polar_reduce_any_kernel[grid](x, out, K, OUTN, rd, BLOCK_K=BLOCK_K)
        return out
