#include "lu_cuda.hpp"

#include <climits>
#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr unsigned int kThreadsPerBlock = 256;

__global__ void compute_pivot_kernel(const double* A,
                                     double* L,
                                     double* U,
                                     size_t dim,
                                     size_t pivot_idx,
                                     int* status) {
  if (*status != 0) {
    return;
  }

  __shared__ double partial[kThreadsPerBlock];
  const size_t tid = threadIdx.x;

  double sum = 0.0;
  for (size_t inner = tid; inner < pivot_idx; inner += blockDim.x) {
    sum += L[pivot_idx * dim + inner] * U[inner * dim + pivot_idx];
  }
  partial[tid] = sum;
  __syncthreads();

  for (size_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      partial[tid] += partial[tid + stride];
    }
    __syncthreads();
  }

  if (tid == 0) {
    const size_t diag_offset = pivot_idx * dim + pivot_idx;
    const double pivot = A[diag_offset] - partial[0];
    L[diag_offset] = 1.0;
    U[diag_offset] = pivot;
    // The last pivot is never used as a divisor.
    if (pivot_idx + 1 < dim && pivot == 0.0) {
      *status = 1;
    }
  }
}

__global__ void compute_partition_kernel(const double* A,
                                         double* L,
                                         double* U,
                                         size_t dim,
                                         size_t pivot_idx,
                                         const int* status) {
  if (*status != 0) {
    return;
  }

  const size_t worker_idx =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t worker_count =
      static_cast<size_t>(gridDim.x) * blockDim.x;
  const double pivot = U[pivot_idx * dim + pivot_idx];

  for (size_t entry_idx = pivot_idx + 1 + worker_idx;
       entry_idx < dim; entry_idx += worker_count) {
    double upper_sum = 0.0;
    double lower_sum = 0.0;
    for (size_t inner = 0; inner < pivot_idx; ++inner) {
      upper_sum += L[pivot_idx * dim + inner] * U[inner * dim + entry_idx];
      lower_sum += L[entry_idx * dim + inner] * U[inner * dim + pivot_idx];
    }
    U[pivot_idx * dim + entry_idx] = A[pivot_idx * dim + entry_idx] - upper_sum;
    L[entry_idx * dim + pivot_idx] =
        (A[entry_idx * dim + pivot_idx] - lower_sum) / pivot;
  }
}

void free_device_buffers(double* d_A, double* d_L, double* d_U, int* d_status) {
  cudaFree(d_A);
  cudaFree(d_L);
  cudaFree(d_U);
  cudaFree(d_status);
}

} // namespace

int cuda_warmup() {
  return cudaFree(nullptr) == cudaSuccess ? 0 : 3;
}

int cuda_factorise(const double* A, double* L, double* U,
                   size_t dim, size_t block_count) {
  if (A == nullptr || L == nullptr || U == nullptr ||
      dim == 0 || dim > SIZE_MAX / dim ||
      dim * dim > SIZE_MAX / sizeof(double) ||
      block_count == 0 || block_count >= INT_MAX) {
    return 2;
  }

  const size_t bytes = dim * dim * sizeof(double);
  double* d_A = nullptr;
  double* d_L = nullptr;
  double* d_U = nullptr;
  int* d_status = nullptr;

  if (cudaMalloc(&d_A, bytes) != cudaSuccess ||
      cudaMalloc(&d_L, bytes) != cudaSuccess ||
      cudaMalloc(&d_U, bytes) != cudaSuccess ||
      cudaMalloc(&d_status, sizeof(int)) != cudaSuccess) {
    free_device_buffers(d_A, d_L, d_U, d_status);
    return 3;
  }

  if (cudaMemcpy(d_A, A, bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemset(d_L, 0, bytes) != cudaSuccess ||
      cudaMemset(d_U, 0, bytes) != cudaSuccess ||
      cudaMemset(d_status, 0, sizeof(int)) != cudaSuccess) {
    free_device_buffers(d_A, d_L, d_U, d_status);
    return 3;
  }

  const auto grid_blocks = static_cast<unsigned int>(block_count);
  for (size_t pivot_idx = 0; pivot_idx < dim; ++pivot_idx) {
    compute_pivot_kernel<<<1, kThreadsPerBlock>>>(
        d_A, d_L, d_U, dim, pivot_idx, d_status);
    if (pivot_idx + 1 < dim) {
      compute_partition_kernel<<<grid_blocks, kThreadsPerBlock>>>(
          d_A, d_L, d_U, dim, pivot_idx, d_status);
    }
  }

  if (cudaGetLastError() != cudaSuccess ||
      cudaDeviceSynchronize() != cudaSuccess) {
    free_device_buffers(d_A, d_L, d_U, d_status);
    return 3;
  }

  int host_status = 0;
  if (cudaMemcpy(&host_status, d_status, sizeof(int),
                 cudaMemcpyDeviceToHost) != cudaSuccess) {
    free_device_buffers(d_A, d_L, d_U, d_status);
    return 3;
  }

  if (host_status == 0) {
    if (cudaMemcpy(L, d_L, bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(U, d_U, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
      free_device_buffers(d_A, d_L, d_U, d_status);
      return 3;
    }
  }

  free_device_buffers(d_A, d_L, d_U, d_status);
  return host_status;
}