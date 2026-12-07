#include "ggml.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern void llm_asm_qwen4_ple_iq4nl_128(const void *, float *, int64_t);

int main(void) {
    ggml_to_float_t reference = ggml_get_type_traits(GGML_TYPE_IQ4_NL)->to_float;
    uint8_t input[72];
    float expected[128];
    float output[130] = { 0 };
    output[0] = output[129] = 1.0f;
    for (uint32_t base = 0; base < 65536; base += 4) {
        for (unsigned block = 0; block < 4; ++block) {
            uint16_t scale = base + block;
            memcpy(input + 18*block, &scale, 2);
            for (unsigned n = 0; n < 16; ++n) {
                input[18*block + 2 + n] = n | ((15 - n) << 4);
            }
        }
        reference(input, expected, 128);
        llm_asm_qwen4_ple_iq4nl_128(input, output + 1, 128);
        if (memcmp(expected, output + 1, sizeof expected) != 0) {
            fprintf(stderr, "IQ4_NL mismatch at scale group %u\n", base);
            return EXIT_FAILURE;
        }
        if (output[0] != 1.0f || output[129] != 1.0f) {
            return EXIT_FAILURE;
        }
    }
    puts("2097152 float values matched the pinned ggml decoder bit for bit");
    return EXIT_SUCCESS;
}
