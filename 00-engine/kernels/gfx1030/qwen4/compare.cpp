// Usage: compare MODEL.gguf OUTPUT.json
#include "llama.h"
#include "gguf.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

static void require(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

template<class T>
static void array(std::ostream & out, const std::vector<T> & values) {
    out << '[';
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) out << ',';
        out << values[i];
    }
    out << ']';
}

static auto read_metadata(const std::string & path) {
    auto meta = std::unique_ptr<gguf_context, decltype(&gguf_free)>(
        gguf_init_from_file(path.c_str(), {true, nullptr}), gguf_free);
    if (!meta) throw std::runtime_error("Could not read GGUF metadata in " + path);
    return meta;
}

static std::string shard_suffix(unsigned number, unsigned count) {
    char suffix[32];
    std::snprintf(suffix, sizeof(suffix), "-%05u-of-%05u.gguf", number, count);
    return suffix;
}

static void check_ple_tensor(const std::string & path) {
    auto meta = read_metadata(path);
    unsigned count = 1;
    const auto key = gguf_find_key(meta.get(), "split.count");
    if (key >= 0) {
        require(gguf_get_kv_type(meta.get(), key) == GGUF_TYPE_UINT16, "Invalid split.count type.");
        count = gguf_get_val_u16(meta.get(), key);
        require(count > 0, "Invalid GGUF shard count.");
    }
    std::string prefix;
    if (count > 1) {
        const auto first = shard_suffix(1, count);
        require(path.size() >= first.size() && path.compare(path.size()-first.size(), first.size(), first) == 0,
                "Supply the first numbered shard of the split model.");
        prefix = path.substr(0, path.size()-first.size());
    }
    unsigned matches = 0;
    for (unsigned i = 1; i <= count; ++i) {
        if (i > 1) meta = read_metadata(prefix + shard_suffix(i, count));
        if (gguf_find_tensor(meta.get(), "per_layer_token_embd.weight") >= 0) {
            ++matches;
            std::cerr << "PLE tensor found in shard " << i << " of " << count << '\n';
        }
    }
    require(matches == 1, "Expected exactly one per_layer_token_embd.weight across the GGUF shards.");
}

int main(int argc, char ** argv) try {
    require(argc == 3, "Usage: compare MODEL.gguf OUTPUT.json");
    ggml_backend_load_all();
    llama_backend_init();
    ggml_backend_dev_t gpu = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto dev = ggml_backend_dev_get(i);
        auto type = ggml_backend_dev_type(dev);
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            require(!gpu, "Expected a single visible GPU. More than one was found.");
            gpu = dev;
        }
    }
    require(gpu, "Expected a single visible GPU. None was found.");
    auto cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    require(cpu && llama_supports_mmap(), "CPU buffers and mmap are required.");
    std::cerr << "GPU: " << ggml_backend_dev_name(gpu) << '\n';

    check_ple_tensor(argv[1]);
    ggml_backend_dev_t devices[] = {gpu, nullptr};
    llama_model_tensor_buft_override placement[] = {
        {R"(^per_layer_token_embd\.weight$)", ggml_backend_dev_buffer_type(cpu)},
        {".*", ggml_backend_dev_buffer_type(gpu)},
        {nullptr, nullptr}
    };
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.tensor_buft_overrides = placement;
    mp.n_gpu_layers = -1;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    mp.main_gpu = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    auto model = std::unique_ptr<llama_model, decltype(&llama_model_free)>(
        llama_model_load_from_file(argv[1], mp), llama_model_free);
    require(bool(model), "Model load failed.");

    constexpr int capacity = 128, steps = 24;
    constexpr char prompt[] = "List the first ten prime numbers in ascending order.";
    auto cp = llama_context_default_params();
    cp.n_threads = cp.n_threads_batch = 4;
    cp.n_ctx = cp.n_batch = cp.n_ubatch = capacity;
    auto ctx = std::unique_ptr<llama_context, decltype(&llama_free)>(
        llama_init_from_model(model.get(), cp), llama_free);
    require(bool(ctx), "Context creation failed.");
    auto batch = std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)>(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    require(bool(batch), "Batch creation failed.");
    auto vocab = llama_model_get_vocab(model.get());
    const int vocab_size = llama_vocab_n_tokens(vocab);
    require(vocab_size > 0, "Model vocabulary is empty.");
    std::vector<llama_token> input(capacity), generated;
    const int count = llama_tokenize(vocab, prompt, sizeof(prompt)-1, input.data(), capacity, true, false);
    require(count > 0 && count <= capacity - steps, "Prompt exceeds the context budget.");
    input.resize(count);

    auto process = [&](const llama_token * tokens, int n, llama_pos pos) {
        llama_batch_ext_clear(batch.get());
        for (int i = 0; i < n; ++i, ++pos) {
            int idx = llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
            require(idx >= 0 && llama_batch_ext_set_pos(batch.get(), idx, &pos) &&
                    llama_batch_ext_set_output_logits(batch.get(), idx, i == n - 1),
                    "Could not build the token batch.");
        }
        const auto start = Clock::now();
        require(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "Inference failed.");
        llama_synchronize(ctx.get());
        return std::chrono::duration<double>(Clock::now() - start).count();
    };
    const double prefill = process(input.data(), count, 0);
    double decode = 0;
    std::vector<float> first, last;
    for (int step = 0; step < steps; ++step) {
        if (step) decode += process(&generated.back(), 1, count + step - 1);
        const float * logits = llama_get_logits_ith(ctx.get(), -1);
        require(logits, "No output logits.");
        require(std::all_of(logits, logits + vocab_size, [](float x){ return std::isfinite(x); }),
                "Non-finite output logits.");
        if (step == 0) first.assign(logits, logits + vocab_size);
        if (step == steps - 1) last.assign(logits, logits + vocab_size);
        generated.push_back(std::max_element(logits, logits + vocab_size) - logits);
    }

    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(argv[2]);
    out << std::setprecision(std::numeric_limits<double>::max_digits10)
        << "{\"prompt\":\"" << prompt << "\",\"prefill_seconds\":" << prefill
        << ",\"decode_seconds\":" << decode << ",\"decode_evaluations\":" << steps-1;
    out << ",\"prompt_ids\":"; array(out, input);
    out << ",\"generated_ids\":"; array(out, generated);
    out << std::setprecision(std::numeric_limits<float>::max_digits10);
    out << ",\"first_logits\":"; array(out, first);
    out << ",\"final_logits\":"; array(out, last);
    out << "}\n";
    out.close();
    return 0;
} catch (const std::exception & error) {
    std::cerr << error.what() << '\n';
    return 1;
}
