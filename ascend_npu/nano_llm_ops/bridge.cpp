#include "runtime/session.h"
#include <algorithm>
#include <exception>
#include <string>
#include <vector>

static thread_local std::string error;
#define API extern "C" __attribute__((visibility("default")))
API const char* nano_error() { return error.c_str(); }
API void* nano_open(const char* model, const char* device) {
  try { return pocketllm::Session::open(model, device).release(); }
  catch (const std::exception& e) { error = e.what(); return nullptr; }
}
API void nano_close(void* ptr) { delete static_cast<pocketllm::Session*>(ptr); }
API int nano_generate(void* ptr, const float* embeddings, int64_t rows,
                              const int32_t* eos, int eos_count, int limit, int32_t* out) {
  try {
    auto& session = *static_cast<pocketllm::Session*>(ptr);
    session.reset();
    session.reserve(rows + limit, 1);
    auto logits = session.forward_embeddings(embeddings, nullptr, rows, 0);
    int64_t token = std::max_element(logits.begin(), logits.end()) - logits.begin();
    int count = 0;
    while (count < limit) {
      out[count++] = static_cast<int32_t>(token);
      if (std::find(eos, eos + eos_count, token) != eos + eos_count || count == limit) break;
      const int32_t input = static_cast<int32_t>(token);
      session.forward(&input, 1, &token);
    }
    return count;
  } catch (const std::exception& e) { error = e.what(); return -1; }
}
