#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern void llm_asm_qwen4_ple_rows(const int64_t *, const uint64_t *,
                                   const uint32_t *, const uint32_t *, int32_t *);

static uint64_t state = 9038049102ULL;

static uint64_t next(void) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

int main(void) {
    for (int trial = 0; trial < 10000; ++trial) {
        int64_t ctx[3];
        uint64_t mult[3];
        uint32_t vocab[16], offset[16];
        int32_t rows[18] = { 0 };
        rows[0] = rows[17] = -1;
        for (int j = 0; j < 3; ++j) {
            ctx[j] = trial % 4 == 0 ? 0 : (int32_t) next();
            mult[j] = next();
        }
        for (int h = 0; h < 16; ++h) {
            vocab[h] = h == 0 ? 1 : (uint32_t) next() | 1U;
            offset[h] = next();
        }
        llm_asm_qwen4_ple_rows(ctx, mult, vocab, offset, &rows[1]);
        for (int h = 0; h < 16; ++h) {
            uint64_t mixed = 0;
            for (int j = 0; j < 2 + h/8; ++j) {
                mixed ^= (uint64_t) ctx[j] * mult[j];
            }
            if (rows[1 + h] != (int32_t) (mixed % vocab[h] + offset[h])) {
                fprintf(stderr, "Row mismatch in trial %d head %d\n", trial, h);
                return EXIT_FAILURE;
            }
        }
        if (rows[0] != -1 || rows[17] != -1) {
            return EXIT_FAILURE;
        }
    }
    puts("160000 PLE row indexes matched the reference");
    return EXIT_SUCCESS;
}
