#include <algorithm>
#include <limits>

namespace {

// View order is [batch, heads, tokens, head dimension]. The AOT signature fixes
// the last stride to one and requires 16-element divisibility on other strides.
uint64_t attention_bytes(const NineToothedTensor &tensor) {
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
    const auto padded_tokens = (tokens + attention_block_tokens - 1) / attention_block_tokens
        * attention_block_tokens;
    if (head_offset + (padded_tokens - 1) * token_stride + head_dim - 1 > max_index) {
        return 0;
    }
    return (head_offset + token_offset + head_dim) * sizeof(uint16_t);
}

bool buffers_overlap(const NineToothedTensor &a, uint64_t a_bytes,
                     const NineToothedTensor &b, uint64_t b_bytes) {
    const auto a_address = reinterpret_cast<uintptr_t>(a.data);
    const auto b_address = reinterpret_cast<uintptr_t>(b.data);
    return a_address <= b_address ? b_address - a_address < a_bytes
                                  : a_address - b_address < b_bytes;
}

} // namespace

extern "C" const char *ss5_attention_layout_error(NineToothedTensor query, NineToothedTensor key,
                                                  NineToothedTensor value, NineToothedTensor output) {
    const auto output_bytes = attention_bytes(output);
    if (!output_bytes) {
        return "output layout";
    }
    const NineToothedTensor inputs[] = {query, key, value};
    const char *layout_errors[] = {"query layout", "key layout", "value layout"};
    for (int index = 0; index < 3; ++index) {
        const auto &input = inputs[index];
        const auto input_bytes = attention_bytes(input);
        if (!input_bytes || !std::equal(input.shape, input.shape + 4, output.shape)) {
            return layout_errors[index];
        }
        if (buffers_overlap(output, output_bytes, input, input_bytes)) {
            return "output overlaps an input";
        }
    }
    return nullptr;
}
