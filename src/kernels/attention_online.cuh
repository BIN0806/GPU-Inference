#pragma once
#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace kvlab::detail {
// Internal launch boundary. The wrapper validates D=32 and all other bounds.
// All pointers are borrowed device storage on the supplied stream.
cudaError_t launch_attention_online(const float* query, const float* keys, const float* values,
                                    const std::int32_t* table, float* output, float* logsumexp,
                                    std::size_t tokens, std::size_t heads,
                                    std::size_t page_tokens, cudaStream_t stream);
}  // namespace kvlab::detail
