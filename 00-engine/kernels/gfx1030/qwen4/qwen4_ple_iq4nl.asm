; Extracted from kernels/sm86/qwen35-moe/host_qwen4.asm.
; Linux x86-64 ggml_to_float_t ABI. Caller checks IQ4_NL and k == 128.
bits 64
default rel
section .rodata
align 16
iq4nl_lut_f32:
    dd -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0
    dd    1.0,   13.0,  25.0,  38.0,  53.0,  69.0,  89.0, 113.0

section .text
; Convert IEEE-754 binary16 in EAX (low 16 bits) to binary32 in XMM0.
; Pure scalar x86-64 (zero AVX/F16C dependency; Ring-0 bare-metal safe!).
; Clobbers EAX, ECX, EDX.
f16_to_f32_scalar:
    mov ecx,eax
    and ecx,0x8000
    shl ecx,16                      ; sign bit in bit 31
    mov edx,eax
    shr edx,10
    and edx,0x1f                    ; exp (5 bits)
    and eax,0x03ff                  ; mant (10 bits)
    test edx,edx
    jz .sub_or_zero
    cmp edx,31
    je .inf_or_nan
    add edx,112                     ; exp - 15 + 127
    shl edx,23
    shl eax,13
    or eax,edx
    or eax,ecx
    movd xmm0,eax
    ret
.sub_or_zero:
    test eax,eax
    jnz .subnorm
    movd xmm0,ecx
    ret
.subnorm:
    ; Normalize subnormal: shift mant left until bit 10 is set
    mov edx,113                     ; 127 - 14
.sn_lp:
    dec edx
    shl eax,1
    test eax,0x0400
    jz .sn_lp
    and eax,0x03ff
    shl edx,23
    shl eax,13
    or eax,edx
    or eax,ecx
    movd xmm0,eax
    ret
.inf_or_nan:
    shl eax,13
    or eax,0x7f800000
    or eax,ecx
    movd xmm0,eax
    ret

; Dequantize one IQ4_NL row (128 elems = 4 blocks of 18 bytes) from RSI -> RDI (float[128]).
; Preserves RBX, RBP, R12..R15.
global llm_asm_qwen4_ple_iq4nl_128:function
llm_asm_qwen4_ple_iq4nl_128:
    xchg rdi,rsi                    ; ggml_to_float_t passes input first
    push rbx
    push r12
    sub rsp,8                       ; align before the conversion call
    lea r12,[iq4nl_lut_f32]
    mov ebx,4                       ; 4 blocks of 32 elems
.blk:
    movzx eax,word [rsi]            ; fp16 d
    call f16_to_f32_scalar          ; xmm0 = d
    add rsi,2
    xor ecx,ecx                     ; j = 0..15
.elem:
    movzx eax,byte [rsi+rcx]
    mov edx,eax
    and eax,15
    shr edx,4
    movss xmm1,[r12+rax*4]
    mulss xmm1,xmm0
    movss [rdi+rcx*4],xmm1          ; out[j]
    movss xmm2,[r12+rdx*4]
    mulss xmm2,xmm0
    movss [rdi+rcx*4+64],xmm2       ; out[j + 16]
    inc ecx
    cmp ecx,16
    jb .elem
    add rsi,16
    add rdi,128                     ; 32 floats
    dec ebx
    jnz .blk
    add rsp,8
    pop r12
    pop rbx
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
