; Qwen4 PLE row selection, extracted from the qwen4_ple_stage host kernel
; in kernels/sm86/qwen35-moe/host_qwen4.asm. Linux x86-64 System V ABI.
; Args: ctx[3] (current first), multipliers[3], vocab[16], offset[16], out[16].
; Context and multipliers are 64-bit. The GGUF loader validates the 32-bit
; vocabulary divisors. Out is signed I32 as required by ggml_get_rows.
bits 64
section .text
global llm_asm_qwen4_ple_rows:function
llm_asm_qwen4_ple_rows:
    mov r9, rdx                     ; div uses rdx for its remainder
    mov r10, [rdi]
    imul r10, [rsi]
    mov rax, [rdi + 8]
    imul rax, [rsi + 8]
    xor r10, rax                    ; mixed_2
    mov r11, [rdi + 16]
    imul r11, [rsi + 16]
    xor r11, r10                    ; mixed_3

    xor esi, esi
.head:
    mov rax, r10
    cmp esi, 8
    cmovae rax, r11
    mov edi, [r9 + rsi*4]           ; widen divisor, retain all 64 hash bits
    xor edx, edx
    div rdi
    add edx, [rcx + rsi*4]
    mov [r8 + rsi*4], edx
    inc esi
    cmp esi, 16
    jb .head
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
