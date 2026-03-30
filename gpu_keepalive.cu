#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <cuda_runtime.h>

namespace {

std::atomic<bool> g_keep_running{true};

void signal_handler(int) {
  g_keep_running.store(false);
}

void install_signal_handlers() {
  std::signal(SIGINT, signal_handler);
  std::signal(SIGTERM, signal_handler);
}

void check_cuda(cudaError_t status, const char* expr, const char* file, int line) {
  if (status == cudaSuccess) {
    return;
  }

  std::fprintf(stderr,
               "CUDA error at %s:%d for %s: %s\n",
               file,
               line,
               expr,
               cudaGetErrorString(status));
  std::exit(EXIT_FAILURE);
}

#define CUDA_CHECK(expr) check_cuda((expr), #expr, __FILE__, __LINE__)

__global__ void fill_kernel(float* data, float seed, int elements) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= elements) {
    return;
  }

  data[index] = seed + static_cast<float>(index % 1024) * 0.0001f;
}

template <int kTile>
__global__ void sgemm_kernel(const float* a, const float* b, float* c, int n) {
  __shared__ float tile_a[kTile][kTile];
  __shared__ float tile_b[kTile][kTile];

  const int row = blockIdx.y * kTile + threadIdx.y;
  const int col = blockIdx.x * kTile + threadIdx.x;

  float value = 0.0f;
  for (int tile_start = 0; tile_start < n; tile_start += kTile) {
    const int a_col = tile_start + threadIdx.x;
    const int b_row = tile_start + threadIdx.y;

    tile_a[threadIdx.y][threadIdx.x] =
        (row < n && a_col < n) ? a[row * n + a_col] : 0.0f;
    tile_b[threadIdx.y][threadIdx.x] =
        (b_row < n && col < n) ? b[b_row * n + col] : 0.0f;

    __syncthreads();

    #pragma unroll
    for (int k = 0; k < kTile; ++k) {
      value += tile_a[threadIdx.y][k] * tile_b[k][threadIdx.x];
    }

    __syncthreads();
  }

  if (row < n && col < n) {
    c[row * n + col] = value;
  }
}

int parse_int_arg(int argc, char** argv, const char* name, int default_value) {
  for (int i = 1; i < argc - 1; ++i) {
    if (std::strcmp(argv[i], name) == 0) {
      return std::atoi(argv[i + 1]);
    }
  }
  return default_value;
}

}  // namespace

int main(int argc, char** argv) {
  install_signal_handlers();

  const int n = parse_int_arg(argc, argv, "--n", 4096);
  if (n <= 0) {
    std::fprintf(stderr, "--n must be positive\n");
    return EXIT_FAILURE;
  }

  constexpr int kTile = 32;
  if (n % kTile != 0) {
    std::fprintf(stderr, "--n must be a multiple of %d for this worker\n", kTile);
    return EXIT_FAILURE;
  }

  const size_t elements = static_cast<size_t>(n) * static_cast<size_t>(n);
  const size_t bytes = elements * sizeof(float);

  float* a = nullptr;
  float* b = nullptr;
  float* c = nullptr;

  // The shell wrapper constrains CUDA_VISIBLE_DEVICES to the requested GPU,
  // so selecting device 0 here maps to the single visible logical device.
  CUDA_CHECK(cudaSetDevice(0));
  CUDA_CHECK(cudaMalloc(&a, bytes));
  CUDA_CHECK(cudaMalloc(&b, bytes));
  CUDA_CHECK(cudaMalloc(&c, bytes));

  const int threads = 256;
  const int blocks = static_cast<int>((elements + threads - 1) / threads);
  fill_kernel<<<blocks, threads>>>(a, 0.25f, static_cast<int>(elements));
  fill_kernel<<<blocks, threads>>>(b, 0.50f, static_cast<int>(elements));
  fill_kernel<<<blocks, threads>>>(c, 0.75f, static_cast<int>(elements));
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  dim3 block(kTile, kTile);
  dim3 grid(n / kTile, n / kTile);

  std::fprintf(stdout, "gpu_keepalive worker started with n=%d\n", n);
  std::fflush(stdout);

  unsigned long long iterations = 0;
  while (g_keep_running.load()) {
    sgemm_kernel<kTile><<<grid, block>>>(a, b, c, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    ++iterations;
    float* old_a = a;
    a = b;
    b = c;
    c = old_a;
  }

  CUDA_CHECK(cudaFree(a));
  CUDA_CHECK(cudaFree(b));
  CUDA_CHECK(cudaFree(c));

  std::fprintf(stdout, "gpu_keepalive worker stopped after %llu iterations\n", iterations);
  std::fflush(stdout);
  return EXIT_SUCCESS;
}
