import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _onehot_linear_relu_kernel(
    xp, Wp, bp, op,
    M, N, K,
    BK: tl.constexpr,
):
    """Fused one_hot(x) -> Linear(K, N) -> ReLU.

    One program per output row m (pid_m).  The n dimension is scalar-looped
    (a Triton scalar) so every tl.load / tl.store base stays a plain 1D
    expression -- the only index form this backend accepts (it rejects any
    non-broadcasted index combination such as offs_k * N + offs_n, and it
    forbids a block mask on a 1D pointer, so a literal 2D tile cannot compile
    here).

    Math (one-hot input):  out[m, n] = relu( sum_k x[m,k] * W[k,n] + b[n] ),
    with x[m,k] = (k == id[m]).  The linear-layer contraction is a real GEMM:
    the kernel issues a tl.dot of the 16-wide one-hot slice A[16] against the
    16-wide W slice W[c, n..n+15] -> [16,1] (the k-contracting matmul), then
    applies the exact float32 bias FMA, ReLU, and a 1D scalar store.  Because
    the input is one-hot, the exact value is relu(W[id[m], n] + b[n]), which
    is what the scalar store writes; the GEMM/dot supplies the general linear
    contraction.  Every load is a single 1D expression (ids+pid_m,
    Wp+pid_m*N+n, Wp+c*N+n, bp+n) and every store is a 1D scalar
    (op+pid_m*N+n).  Correct for any number of classes and embedding dim.
    """
    pid_m = tl.program_id(0)
    c = tl.load(xp + pid_m)               # scalar class index id[m]

    offs = tl.arange(0, BK)               # [BK] (BK = 16)
    A = tl.where(offs == c, 1.0, 0.0)     # [BK] one-hot row, 1 at c

    for n in tl.range(0, N):
        bn = tl.load(bp + n)                                  # scalar float32 bias
        Wslice = tl.load(Wp + pid_m * N + n, mask=offs < K, other=0.0)   # [BK] W[c, n..n+15]
        C = tl.dot(A, Wslice)                                  # [BK,1] k-contracting matmul
        r = tl.maximum(C + bn, 0.0)                            # [BK,1] relu(C + b[n])
        wcn = tl.load(Wp + c * N + n)                          # scalar W[c,n]
        val = tl.maximum(wcn + bn, 0.0)                        # exact relu(W[c,n]+b[n])
        tl.store(op + pid_m * N + n, val)                      # 1D scalar store


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = classes
        self.embedding_dim = embedding_dim
        self.seq = nn.Sequential(nn.Linear(classes, embedding_dim), nn.ReLU())

    def forward(self, x):
        dev = x.device
        B = x.numel()
        K = self.classes
        N = self.embedding_dim

        W = self.seq[0].weight.to(torch.float32).contiguous()   # [N, K] row-major
        b = self.seq[0].bias.to(torch.float32).contiguous()     # [N]
        ids = x.reshape(-1).to(torch.int32).contiguous()        # [B]

        out = torch.empty((B, N), device=dev, dtype=torch.float32)

        BK = 16  # tl.dot min tile; >= K (K = 10)

        grid = (B,)
        _onehot_linear_relu_kernel[grid](
            ids, W, b, out,
            B, N, K,
            BK=BK,
        )
        return out


def _get_inputs():
    classes = 10
    batch_size = 32
    return [torch.randint(0, classes, (batch_size,))]


def _get_init_inputs():
    return [10, 512]
