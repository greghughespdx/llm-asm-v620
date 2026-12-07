// Usage: jq -r '.generated_ids[]' RESULT.json | read_tokens MODEL.gguf
#include "llama.h"
#include <charconv>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char ** argv) try {
    if (argc != 2) throw std::runtime_error("Supply the model path and pipe token IDs to stdin.");
    llama_backend_init();
    ggml_backend_dev_t devices[] = {nullptr};
    auto params = llama_model_default_params();
    params.vocab_only = true;
    params.devices = devices;
    params.n_gpu_layers = 0;
    auto model = std::unique_ptr<llama_model, decltype(&llama_model_free)>(
        llama_model_load_from_file(argv[1], params), llama_model_free);
    if (!model) throw std::runtime_error("Vocabulary load failed.");
    const auto vocab = llama_model_get_vocab(model.get());
    std::vector<llama_token> ids;
    std::string word;
    while (std::cin >> word) {
        llama_token id;
        auto parsed = std::from_chars(word.data(), word.data() + word.size(), id);
        if (parsed.ec != std::errc{} || parsed.ptr != word.data() + word.size() ||
            id < 0 || id >= llama_vocab_n_tokens(vocab)) throw std::runtime_error("Invalid token ID.");
        ids.push_back(id);
    }
    if (!std::cin.eof() || ids.size() != 24) throw std::runtime_error("Expected 24 generated IDs.");
    std::vector<char> text(256);
    int n = llama_detokenize(vocab, ids.data(), ids.size(), text.data(), text.size(), false, true);
    if (n < 0) {
        text.resize(-static_cast<int64_t>(n));
        n = llama_detokenize(vocab, ids.data(), ids.size(), text.data(), text.size(), false, true);
    }
    if (n < 0) throw std::runtime_error("Detokenization failed.");
    std::cout.write(text.data(), n) << '\n';
    return std::cout ? 0 : 1;
} catch (const std::exception & error) {
    std::cerr << error.what() << '\n';
    return 1;
}
