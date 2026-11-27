#include <algorithm>
#include <limits>

namespace {

// Causal GQA layout guard: View order is [batch, heads, tokens, head_dim=128].
// Allows H_q >= H_kv with H_q % H_kv == 0 (e.g. Qwen3-VL 32B TP=8: 8 Q heads, 1 KV head).
uint64_t causal_attention_bytes(const NineToothedTensor &tensor) {
    constexpr uint64_t head_dim = 128;
    constexpr uint64_t max_index = std::numeric_limits<int32_t>::max();
    if (!tensor.data || reinterpret_cast<uintptr_t>(tensor.data) % 16
        || !tensor.shape || !tensor.strides || tensor.shape[0] != 1
        || tensor.shape[3] != head_dim || tensor.strides[3] != 1) {
        return 0;
    }
    const auto heads = tensor.shape[1];
    const auto tokens = tensor.shape[2];
    if (heads == 0 || heads > max_index || tokens == 0 || tokens > max_index) {
        return 0;
    }
    for (int dim = 0; dim < 3; ++dim) {
        const auto stride = tensor.strides[dim];
        if (stride < 0 || static_cast<uint64_t>(stride) > max_index || stride % 16) {
            return 0;
        }
    }
    const auto head_stride = static_cast<uint64_t>(tensor.strides[1]);
    const auto token_stride = static_cast<uint64_t>(tensor.strides[2]);
    const auto head_offset = (heads - 1) * head_stride;
    const auto token_offset = (tokens - 1) * token_stride;
    if ((heads > 1 && head_stride < head_dim)
        || (tokens > 1 && token_stride < head_dim)
        || (heads > 1 && tokens > 1
            && token_stride < head_offset + head_dim && head_stride < token_offset + head_dim)) {
        return 0;
    }
    const auto padded_tokens =
        (tokens + attention_block_tokens - 1) / attention_block_tokens * attention_block_tokens;
    if (head_offset + (padded_tokens - 1) * token_stride + head_dim - 1 > max_index) {
        return 0;
    }
    return (head_offset + token_offset + head_dim) * sizeof(uint16_t);
}

bool causal_buffers_overlap(const NineToothedTensor &a, uint64_t a_bytes,
                            const NineToothedTensor &b, uint64_t b_bytes) {
    const auto a_addr = reinterpret_cast<uintptr_t>(a.data);
    const auto b_addr = reinterpret_cast<uintptr_t>(b.data);
    return a_addr <= b_addr ? (b_addr - a_addr < a_bytes) : (a_addr - b_addr < b_bytes);
}

} // namespace

extern "C" const char *ss5_causal_attention_layout_error(
    NineToothedTensor query, NineToothedTensor key,
    NineToothedTensor value, NineToothedTensor output) {
    const auto output_bytes = causal_attention_bytes(output);
    if (!output_bytes) {
        return "output layout";
    }
    const auto query_bytes = causal_attention_bytes(query);
    if (!query_bytes || !std::equal(query.shape, query.shape + 4, output.shape)) {
        return "query layout";
    }
    if (causal_buffers_overlap(output, output_bytes, query, query_bytes)) {
        return "output overlaps query";
    }
    const auto key_bytes = causal_attention_bytes(key);
    if (!key_bytes
        || key.shape[0] != query.shape[0]
        || key.shape[2] != query.shape[2]
        || key.shape[3] != query.shape[3]
        || query.shape[1] % key.shape[1] != 0) {
        return "key layout";
    }
    if (causal_buffers_overlap(output, output_bytes, key, key_bytes)) {
        return "output overlaps key";
    }
    const auto value_bytes = causal_attention_bytes(value);
    if (!value_bytes || !std::equal(value.shape, value.shape + 4, key.shape)) {
        return "value layout";
    }
    if (causal_buffers_overlap(output, output_bytes, value, value_bytes)) {
        return "output overlaps value";
    }
    return nullptr;
}
