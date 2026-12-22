// src/ee/micro_fiber.cpp
#include "ee/micro_fiber.hpp"

#include <algorithm>
#include <cstring>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#endif

extern "C" void ps2_micro_fiber_trampoline() noexcept;

// ============================================================================
// Pure User-Space x86-64 Cooperative Context Switch & Entry Trampoline
// Zero syscalls, zero _setjmpex/SEH unwind, full Win64 TEB stack bounds swap.
// ============================================================================
#if defined(_WIN32) && (defined(__x86_64__) || defined(_M_X64))

#if defined(__GNUC__) || defined(__clang__)
asm(
    ".text\n"
    ".p2align 4\n"
    ".globl ps2_micro_fiber_switch\n"
    "ps2_micro_fiber_switch:\n"
    // %rcx = from (MicroFiberContext*), %rdx = to (MicroFiberContext*)
    // Save caller return address & post-return 16-byte-aligned RSP
    "movq (%rsp), %rax\n"
    "leaq 8(%rsp), %r8\n"
    "movq %r8,  0x00(%rcx)\n"
    "movq %rax, 0x08(%rcx)\n"
    // Save Win64 callee-saved GPRs
    "movq %rbx, 0x10(%rcx)\n"
    "movq %rbp, 0x18(%rcx)\n"
    "movq %rdi, 0x20(%rcx)\n"
    "movq %rsi, 0x28(%rcx)\n"
    "movq %r12, 0x30(%rcx)\n"
    "movq %r13, 0x38(%rcx)\n"
    "movq %r14, 0x40(%rcx)\n"
    "movq %r15, 0x48(%rcx)\n"
    // Save Win64 TEB stack bounds (StackBase, StackLimit, DeallocationStack)
    "movq %gs:0x08, %rax\n"
    "movq %gs:0x10, %r8\n"
    "movq %gs:0x1478, %r9\n"
    "movq %rax, 0x50(%rcx)\n"
    "movq %r8,  0x58(%rcx)\n"
    "movq %r9,  0x60(%rcx)\n"
    // Save MXCSR + Win64 callee-saved XMM6..XMM15
    "stmxcsr    0x68(%rcx)\n"
    "movaps %xmm6,  0x70(%rcx)\n"
    "movaps %xmm7,  0x80(%rcx)\n"
    "movaps %xmm8,  0x90(%rcx)\n"
    "movaps %xmm9,  0xA0(%rcx)\n"
    "movaps %xmm10, 0xB0(%rcx)\n"
    "movaps %xmm11, 0xC0(%rcx)\n"
    "movaps %xmm12, 0xD0(%rcx)\n"
    "movaps %xmm13, 0xE0(%rcx)\n"
    "movaps %xmm14, 0xF0(%rcx)\n"
    "movaps %xmm15, 0x100(%rcx)\n"
    // Restore Win64 TEB stack bounds from 'to'
    "movq 0x50(%rdx), %rax\n"
    "movq 0x58(%rdx), %r8\n"
    "movq 0x60(%rdx), %r9\n"
    "movq %rax, %gs:0x08\n"
    "movq %r8,  %gs:0x10\n"
    "movq %r9,  %gs:0x1478\n"
    // Restore MXCSR + XMM6..XMM15
    "ldmxcsr    0x68(%rdx)\n"
    "movaps 0x70(%rdx),  %xmm6\n"
    "movaps 0x80(%rdx),  %xmm7\n"
    "movaps 0x90(%rdx),  %xmm8\n"
    "movaps 0xA0(%rdx),  %xmm9\n"
    "movaps 0xB0(%rdx),  %xmm10\n"
    "movaps 0xC0(%rdx),  %xmm11\n"
    "movaps 0xD0(%rdx),  %xmm12\n"
    "movaps 0xE0(%rdx),  %xmm13\n"
    "movaps 0xF0(%rdx),  %xmm14\n"
    "movaps 0x100(%rdx), %xmm15\n"
    // Restore callee-saved GPRs
    "movq 0x10(%rdx), %rbx\n"
    "movq 0x18(%rdx), %rbp\n"
    "movq 0x20(%rdx), %rdi\n"
    "movq 0x28(%rdx), %rsi\n"
    "movq 0x30(%rdx), %r12\n"
    "movq 0x38(%rdx), %r13\n"
    "movq 0x40(%rdx), %r14\n"
    "movq 0x48(%rdx), %r15\n"
    // Switch stack and jump directly to restored RIP
    "movq 0x08(%rdx), %rax\n"
    "movq 0x00(%rdx), %rsp\n"
    "jmpq *%rax\n"

    ".p2align 4\n"
    ".globl ps2_micro_fiber_trampoline\n"
    "ps2_micro_fiber_trampoline:\n"
    // Entered with 16-byte-aligned RSP, r12 = EntryFn, r13 = void* user
    "movq %r13, %rcx\n"
    "subq $32, %rsp\n"    // 32-byte Win64 home/shadow space; RSP remains 16-byte aligned before callq
    "callq *%r12\n"       // Pushes 8-byte ret addr -> EntryFn sees RSP % 16 == 8 per Win64 ABI
    "ud2\n"
);
#else
#error "MicroFiber x86-64 Win64 assembly requires Clang/GCC inline asm (or MASM unit)."
#endif

#elif !defined(_WIN32) && defined(__x86_64__)

asm(
    ".text\n"
    ".p2align 4\n"
    ".globl ps2_micro_fiber_switch\n"
    "ps2_micro_fiber_switch:\n"
    // SysV x86-64: %rdi = from, %rsi = to
    "movq (%rsp), %rax\n"
    "leaq 8(%rsp), %rcx\n"
    "movq %rcx, 0x00(%rdi)\n"
    "movq %rax, 0x08(%rdi)\n"
    "movq %rbx, 0x10(%rdi)\n"
    "movq %rbp, 0x18(%rdi)\n"
    "movq %r12, 0x30(%rdi)\n"
    "movq %r13, 0x38(%rdi)\n"
    "movq %r14, 0x40(%rdi)\n"
    "movq %r15, 0x48(%rdi)\n"
    "stmxcsr    0x68(%rdi)\n"
    "ldmxcsr    0x68(%rsi)\n"
    "movq 0x10(%rsi), %rbx\n"
    "movq 0x18(%rsi), %rbp\n"
    "movq 0x30(%rsi), %r12\n"
    "movq 0x38(%rsi), %r13\n"
    "movq 0x40(%rsi), %r14\n"
    "movq 0x48(%rsi), %r15\n"
    "movq 0x08(%rsi), %rax\n"
    "movq 0x00(%rsi), %rsp\n"
    "jmpq *%rax\n"

    ".p2align 4\n"
    ".globl ps2_micro_fiber_trampoline\n"
    "ps2_micro_fiber_trampoline:\n"
    "movq %r13, %rdi\n"
    "callq *%r12\n"
    "ud2\n"
);

#else
#error "MicroFiber requires x86-64 architecture."
#endif

namespace ps2::ee {

MicroFiber::MicroFiber(MicroFiber&& other) noexcept
    : ctx_(other.ctx_),
      alloc_base_(other.alloc_base_),
      total_alloc_bytes_(other.total_alloc_bytes_),
      usable_stack_bytes_(other.usable_stack_bytes_) {
    other.ctx_                = MicroFiberContext{};
    other.alloc_base_         = nullptr;
    other.total_alloc_bytes_  = 0u;
    other.usable_stack_bytes_ = 0u;
}

MicroFiber& MicroFiber::operator=(MicroFiber&& other) noexcept {
    if (this != &other) {
        destroy();
        ctx_                      = other.ctx_;
        alloc_base_               = other.alloc_base_;
        total_alloc_bytes_        = other.total_alloc_bytes_;
        usable_stack_bytes_       = other.usable_stack_bytes_;
        other.ctx_                = MicroFiberContext{};
        other.alloc_base_         = nullptr;
        other.total_alloc_bytes_  = 0u;
        other.usable_stack_bytes_ = 0u;
    }
    return *this;
}

bool MicroFiber::create(std::size_t usable_stack_bytes) noexcept {
    destroy();

    const std::size_t clamped = std::max(usable_stack_bytes, kMinStackBytes);
    const std::size_t aligned_usable = (clamped + (kGuardPageBytes - 1u)) & ~(kGuardPageBytes - 1u);
    const std::size_t total_bytes    = aligned_usable + kGuardPageBytes;

#if defined(_WIN32)
    void* mem = VirtualAlloc(nullptr, total_bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (mem == nullptr) {
        return false;
    }
    DWORD old_prot = 0;
    if (!VirtualProtect(mem, kGuardPageBytes, PAGE_NOACCESS, &old_prot)) {
        VirtualFree(mem, 0u, MEM_RELEASE);
        return false;
    }
    alloc_base_ = static_cast<uint8_t*>(mem);
#else
    void* mem = mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) {
        return false;
    }
    if (mprotect(mem, kGuardPageBytes, PROT_NONE) != 0) {
        munmap(mem, total_bytes);
        return false;
    }
    alloc_base_ = static_cast<uint8_t*>(mem);
#endif

    total_alloc_bytes_  = total_bytes;
    usable_stack_bytes_ = aligned_usable;

    ctx_               = MicroFiberContext{};
    ctx_.dealloc_stack = reinterpret_cast<uintptr_t>(alloc_base_);
    ctx_.stack_limit   = reinterpret_cast<uintptr_t>(alloc_base_ + kGuardPageBytes);
    ctx_.stack_base    = reinterpret_cast<uintptr_t>(alloc_base_ + total_alloc_bytes_);
    ctx_.mxcsr         = kDefaultGuestMxcsr;
    return true;
}

void MicroFiber::destroy() noexcept {
    if (alloc_base_ != nullptr) {
#if defined(_WIN32)
        VirtualFree(alloc_base_, 0u, MEM_RELEASE);
#else
        munmap(alloc_base_, total_alloc_bytes_);
#endif
        alloc_base_ = nullptr;
    }
    total_alloc_bytes_  = 0u;
    usable_stack_bytes_ = 0u;
    ctx_                = MicroFiberContext{};
}

void MicroFiber::reset(EntryFn entry_fn, void* user, uint32_t mxcsr) noexcept {
    if (alloc_base_ == nullptr) return;

    const uint64_t sb = reinterpret_cast<uintptr_t>(alloc_base_ + total_alloc_bytes_);
    const uint64_t sl = reinterpret_cast<uintptr_t>(alloc_base_ + kGuardPageBytes);
    const uint64_t da = reinterpret_cast<uintptr_t>(alloc_base_);

    ctx_               = MicroFiberContext{};
    ctx_.stack_base    = sb;
    ctx_.stack_limit   = sl;
    ctx_.dealloc_stack = da;
    ctx_.mxcsr         = mxcsr;
    ctx_.rsp           = sb - 16u; // Guaranteed 16-byte aligned before trampoline's subq $32 + callq
    ctx_.rip           = reinterpret_cast<uintptr_t>(&ps2_micro_fiber_trampoline);
    ctx_.r12           = reinterpret_cast<uintptr_t>(entry_fn);
    ctx_.r13           = reinterpret_cast<uintptr_t>(user);
}

} // namespace ps2::ee
