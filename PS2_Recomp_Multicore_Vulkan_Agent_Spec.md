# Especificação de Arquitetura e Implementação: Runtime Multi-Core e Renderer Vulkan 1.3 para Static Recomp de PlayStation 2

**Documento de Engenharia Otimizado para Agentes Autônomos de Código (Neon)**  
**Padrão Alvo:** C++20 | SIMD: x86-64 AVX2 + FMA + SSE4.1 | GPU: Vulkan 1.3 Core + Bindless + Fragment Shader Interlock

## 0. Contrato de Execução e Diretivas para o Agente (Agent Directives)

Este documento define a arquitetura completa de referência para implementar o runtime paralelo, o desempacotador `VIF1`, o extrator/recompilador estático AOT de microcódigo `VU1` e o renderizador híbrido `Graphics Synthesizer (GS)` em Vulkan 1.3 para projetos de recompilação estática de PlayStation 2.

### Regras Inegociáveis de Implementação (Hard Invariants)

1. **Proibido Usar Mutex Global Entre EE, VU1 e GS:** Toda comunicação entre a thread principal do Emotion Engine (EE), o pool de workers SIMD da VU1, o subsistema HLE do IOP e a thread do Frame Graph Vulkan deve ocorrer exclusivamente por filas *lock-free* alinhadas em linhas de cache de 64 bytes (`alignas(64)`) e arenas lineares por *epoch* de frame.
2. **Semântica Não-IEEE 754 Obrigatória:** O FPU (`COP1`), a `VU0` e a `VU1` do PS2 não possuem `NaN` nem `Inf` (o expoente `0xFF` representa valores finitos até $\pm 2^{129}$), descartam denormais para zero e truncam em direção a zero. Todas as threads de CPU que executam código EE/VU devem inicializar `_MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON)` e `_MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON)`, aplicando sanitização vetorial (`vu_clamp_finite`) antes de divisões, recíprocos e conversões `FTOI`.
3. **Correção de Overflow no `FTOI0/4/12/15` em x86-64:** Nunca invoque `_mm_cvttps_epi32` diretamente sem saturar valores maiores ou iguais a $2^{31}$ (`2147483648.0f`), pois o x86 retorna `0x80000000` (*Integer Indefinite*, negativo), invertendo coordenadas de vértices fora do *guard-band*.
4. **Snapshot Imediato da Scratchpad (`0x70000000`):** Os 16 KiB de Scratchpad RAM (SPRAM) são reutilizados pelos jogos imediatamente após disparar `Dn_CHCR.STR = 1`. Qualquer cadeia `DMAtag` que referencie endereços na SPRAM (`addr & 0x70000000 == 0x70000000` ou bit `SPR` ativo na tag) deve ter seu payload copiado sincronamente para a arena de DMA antes de retornar à função C++ recompilada do EE.
5. **Preservação de `float32` Pré-`FTOI4` (Shadow Float Buffer):** O código emitido pelo recompilador AOT da VU1 deve manter a memória original `vu_mem[1024]` intacta em inteiros `12.4` (para compatibilidade com leituras `ILW`/`MTIR` e flag `ADC`), mas gravar paralelamente os vetores `float32` pré-quantização em `shadow_f32[1024]` + `shadow_mask[16]`. O parser `XGKICK` deve fundir o `float32` da sombra com o bit `ADC` do inteiro original.
6. **Zero Geometry Shaders e Zero `VkDescriptorSet` por Draw no Vulkan:** Expansão de `SPRITE` e `TRIANGLE_FAN` ocorre no montador de primitivas (ou via *index buffer* estático de *quads*). Todas as texturas vivem em um único array *bindless* (`VK_EXT_descriptor_indexing`), e estados por primitiva/batch são lidos via `VK_KHR_buffer_device_address` indexado por `gl_BaseInstance`.
7. **VRAM de 4 MiB Canônica em `SSBO` + `VK_EXT_fragment_shader_interlock`:** Os 4 MiB de eDRAM do GS são modelados como um `VkBuffer` (`DEVICE_LOCAL`) rastreado em granularidade de páginas (8 KiB) e blocos (256 B). Draws simples usam *Fast-Path* raster com *Early-Z*; draws com blending `0x80` sujeito a *wrapping*, `DATE`, `PABE` ou `AFAIL` parcial usam *programmable blending* ordenado por pixel via `GL_ARB_fragment_shader_interlock`.

### Estrutura de Diretórios Alvo do Repositório

```text
ps2_recomp_engine/
├── CMakeLists.txt
├── include/
│   ├── common/
│   │   ├── spsc_queue.hpp           # Filas lock-free SPSC e arenas de frame
│   │   ├── simd_ps2_math.hpp        # Helpers AVX2/SSE4.1 não-IEEE, FTOI4, CLIP
│   │   └── xxhash64.hpp             # Hashing rápido para microprogramas e CLUTs
│   ├── ee/
│   │   ├── ee_context.hpp           # R5900 GPR 128-bit, COP1, VU0 Macro, SPRAM 16KB
│   │   └── dmac_walker.hpp          # Parser de DMAtags (Source/Dest Chain, MFIFO)
│   ├── vif_vu1/
│   │   ├── vif1_unpack.hpp          # Desempacotador VIF1 AVX2 + TOP/TOPS/DBF
│   │   ├── vu1_context.hpp          # Estado VU1 + Shadow Float Memory pré-FTOI4
│   │   └── vu1_aot_registry.hpp     # Tabela de dispatch O(1) de kernels VU1 AOT
│   ├── gif/
│   │   ├── gif_arbitrator.hpp       # Arbitragem PATH 1, PATH 2, PATH 3 + PATH3 MASK
│   │   └── semantic_tags.hpp        # Tags Recomp-Aware (UI_2D, WORLD_3D, POSTFX_HLE)
│   └── gs_vk/
│       ├── gs_state.hpp             # Registradores internos do GS e decodificação
│       ├── vram_page_tracker.hpp    # Rastreador de 512 páginas / 16384 blocos
│       ├── vk_bindless_table.hpp    # Array global de texturas e samplers
│       └── vk_gs_renderer.hpp       # Frame Graph, Uber-Batching BDA e ROV Pipeline
├── src/
│   ├── ee/dmac_walker.cpp
│   ├── vif_vu1/vif1_unpack_avx2.cpp
│   ├── vif_vu1/xgkick_parser.cpp
│   ├── gif/gif_arbitrator.cpp
│   ├── iop_hle/iop_async_service.cpp
│   └── gs_vk/
│       ├── vram_page_tracker.cpp
│       ├── vk_gs_renderer.cpp
│       └── shaders/
│           ├── gs_swizzle_upload.comp
│           ├── gs_unswizzle_clut.comp
│           ├── gs_uber.vert
│           ├── gs_fast.frag
│           └── gs_interlock_rov.frag
└── tools/
    └── vu1_aot_compiler/
        ├── mpg_extractor.py         # Extrator de blobs VIF1 MPG de ELFs e dumps
        ├── vu1_cfg_lifter.hpp       # Decodificador VLIW 64-bit e construtor de CFG
        ├── vu1_cycle_sim.hpp        # Simulador estático FMAC/FDIV/MAC/CLIP/VI
        └── vu1_cpp_emitter.cpp      # Gerador de código C++20 + AVX2 com Shadow FTOI4
```

## 1. Arquitetura Multi-Core, Filas Lock-Free e Captura de DMA

### 1.1 Topologia de Threads do Runtime

```mermaid
flowchart LR
    EE["Thread 1: EE Core Recomp (C++20 + VU0 AVX2)"] -->|"DMA Snapshot + SPSC"| VIF["Thread 2: VIF1 Unpack + Scheduler"]
    EE -->|"SIF RPC Queue"| IOP["Thread 3: IOP HLE + SPU2 SIMD Mixer"]
    VIF -->|"Jobs Stateless"| POOL["Worker Pool: Kernels VU1 AOT (AVX2)"]
    POOL -->|"PATH 1 (XGKICK) + Shadow f32"| GIF["Thread 4: GIF Arbitrator + Frame Graph"]
    VIF -->|"PATH 2 (DIRECT)"| GIF
    EE -->|"PATH 3 (CH2 GIF)"| GIF
    GIF -->|"VkCommandBuffer + Timeline Sem"| VK["GPU: Compute VRAM + Raster/ROV"]
```

### 1.2 Implementação da Fila SPSC Lock-Free e Arena de Snapshot DMA

```cpp
// include/common/spsc_queue.hpp
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <new>
#include <optional>
#include <type_traits>

namespace ps2::runtime {

template <typename T, std::size_t CapacityPow2>
requires ((CapacityPow2 & (CapacityPow2 - 1)) == 0) && std::is_trivially_copyable_v<T>
class SpscRingQueue {
    static constexpr std::size_t kMask = CapacityPow2 - 1;

    alignas(64) std::atomic<std::size_t> head_{0};
    alignas(64) std::size_t cached_tail_{0};

    alignas(64) std::atomic<std::size_t> tail_{0};
    alignas(64) std::size_t cached_head_{0};

    alignas(64) T slots_[CapacityPow2]{};

public:
    [[nodiscard]] bool try_push(const T& item) noexcept {
        const std::size_t h = head_.load(std::memory_order_relaxed);
        if (h - cached_tail_ == CapacityPow2) {
            cached_tail_ = tail_.load(std::memory_order_acquire);
            if (h - cached_tail_ == CapacityPow2) {
                return false; // Fila cheia
            }
        }
        slots_[h & kMask] = item;
        head_.store(h + 1, std::memory_order_release);
        return true;
    }

    [[nodiscard]] bool try_pop(T& out) noexcept {
        const std::size_t t = tail_.load(std::memory_order_relaxed);
        if (cached_head_ == t) {
            cached_head_ = head_.load(std::memory_order_acquire);
            if (cached_head_ == t) {
                return false; // Fila vazia
            }
        }
        out = slots_[t & kMask];
        tail_.store(t + 1, std::memory_order_release);
        return true;
    }
};

// Arena linear triple-buffered (1 por frame em voo) para snapshots zero-lock de Scratchpad/DMA
class FrameLinearArena {
    uint8_t*    base_     = nullptr;
    std::size_t capacity_ = 0;
    std::size_t offset_   = 0;

public:
    void init(uint8_t* backing_mem, std::size_t cap_bytes) noexcept {
        base_     = backing_mem;
        capacity_ = cap_bytes;
        offset_   = 0;
    }

    void reset() noexcept { offset_ = 0; }

    [[nodiscard]] uint8_t* alloc_aligned(std::size_t bytes, std::size_t align = 16) noexcept {
        const std::size_t aligned = (offset_ + (align - 1)) & ~(align - 1);
        if (aligned + bytes > capacity_) [[unlikely]] return nullptr;
        offset_ = aligned + bytes;
        return base_ + aligned;
    }
};

} // namespace ps2::runtime
```

### 1.3 Walker de `DMAtag` (Canais `VIF1 = CH1`, `GIF = CH2`, `fromSPR = CH9`) e MFIFO

Quando o código recompilado do EE escreve `STR = 1` em `D1_CHCR` (VIF1) ou `D2_CHCR` (GIF), execute a linearização imediata das tags de 128 bits (`DMAtag`) no próprio contexto da thread EE antes de despachar:

| `ID` (bits 28..30 da DMAtag) | Nome | Endereço dos `QWC` Quadwords | Próxima `DMAtag` | Fim da Cadeia? |
| :--- | :--- | :--- | :--- | :--- |
| `0` (`000b`) | `REFE` | `ADDR` (bits 32..62) | Encerra após transferir | **Sim** |
| `1` (`001b`) | `CNT` | Logo após a tag (`TAG_ADDR + 16`) | `TAG_ADDR + 16 + QWC * 16` | Não |
| `2` (`010b`) | `NEXT` | Logo após a tag (`TAG_ADDR + 16`) | `ADDR` | Não |
| `3` (`011b`) | `REF` | `ADDR` | `TAG_ADDR + 16` | Não |
| `4` (`100b`) | `REFS` | `ADDR` (com controle de stall) | `TAG_ADDR + 16` | Não |
| `5` (`101b`) | `CALL` | Logo após a tag (`TAG_ADDR + 16`) | Empilha retorno em `ASR0/1`, salta p/ `ADDR` | Não |
| `6` (`110b`) | `RET` | Logo após a tag (`TAG_ADDR + 16`) | Desempilha `ASR0/1` (encerra se pilha vazia) | Condicional |
| `7` (`111b`) | `END` | Logo após a tag (`TAG_ADDR + 16`) | Encerra imediatamente | **Sim** |

* **Regra de Captura de Memória:**
  * Se `bit 63` da `DMAtag` (`SPR == 1`) ou `(addr & 0x70000000) == 0x70000000`: copie imediatamente `QWC * 16` bytes de `ee_ctx.scratchpad[addr & 0x3FF0]` para a `FrameLinearArena`.
  * Se `D1_CHCR.TTE == 1` (*Tag Transfer Enable*): inclua os 64 bits superiores da própria `DMAtag` (`[127:64]`, que contêm dois `VIFcodes` iniciais!) nos primeiros 8 bytes do fluxo entregue ao `VIF1`.
  * Se o jogo usa **MFIFO** (`D_CTRL.MFD == 2` para VIF1 ou `3` para GIF): o canal `CH8` (`fromSPR`) grava blocos circulares em `D_RBOR` com máscara `D_RBSR`. Como a arena linear já faz o snapshot no `CH8`, o consumidor `VIF1`/`GIF` apenas avança `D1_TADR` / `D2_TADR` atomicamente (`std::memory_order_release`) para liberar espaço no anel caso o EE consulte `TADR == MADR`.

### 1.4 Arbitrador Determinístico do GIF (`PATH 1`, `PATH 2`, `PATH 3` e `PATH3 MASK`)

O GIF recebe pacotes de três origens. Para rodar a `VU1` em múltiplos cores sem corromper texturas enviadas pelo `PATH 3`:

1. Cada comando submetido pelo `EE` ao `VIF1` (`CH1`) ou diretamente ao `GIF` (`CH2 / PATH 3`) recebe um **`uint64_t causal_seq_id` monotônico** gerado na thread EE no momento do `DMA Kick`.
2. Quando o `VIF1` processa `MSKPATH3(mask)` (opcode `0x06`) ou `VIFcode` com bit de máscara: ele emite um evento `GifEvent::SetPath3Mask{seq_id, masked}` na fila de controle do GIF.
3. Quando o `VIF1` processa `DIRECT` (`0x50`) ou `DIRECTHL` (`0x51`): emite `GifEvent::Path2Packet{seq_id, span}` (`DIRECTHL` não interrompe uma transferência `PATH 3` no meio de um pacote `IMAGE`, apenas nas fronteiras de `EOP`).
4. Quando o `VIF1` encontra `MSCAL` / `MSCNT`: aloca um `slot_seq_id` na fila de ordenação do GIF e despacha a execução do kernel `VU1 AOT` para o Worker Pool. Todos os `XGKICK` gerados por aquele `MSCAL` são gravados no buffer daquele `slot_seq_id`.
5. A **Thread 4 (Arbitrador GIF)** retira os eventos em ordem estrita de `seq_id`, intercalando `PATH 3` somente quando `path3_masked == false` e na fronteira de `GIFtag.EOP == 1` (ou imediatamente entre fatias se `GIF_MODE.IMT == 1` e `FLG == IMAGE`).

## 2. Motor `VIF1 UNPACK` Vetorizado em C++20 / AVX2

O desempacotador `VIF1` alimenta a `VU Mem` de 16 KiB antes de cada `MSCAL`. Implementá-lo em AVX2 evita que a preparação de vértices vire gargalo serial.

### 2.1 Especificação Completa dos Formatos `UNPACK` (`CMD = 0x60..0x7F`)

Seja `vn = (cmd >> 2) & 0x3` e `vl = cmd & 0x3`:

| Opcode (`m=0 / m=1`) | Formato (`vn-vl`) | Bits por Canal | Bytes por Vetor Lido | Expansão nos Canais Não Presentes (`Y, Z, W`) |
| :--- | :--- | :--- | :--- | :--- |
| `0x60 / 0x70` | `S-32` | 32 | 4 B | Broadcast: `X = Y = Z = W = s0` |
| `0x61 / 0x71` | `S-16` | 16 (`USN` sign/zero) | 2 B | Broadcast: `X = Y = Z = W = ext32(s0)` |
| `0x62 / 0x72` | `S-8` | 8 (`USN` sign/zero) | 1 B | Broadcast: `X = Y = Z = W = ext32(s0)` |
| `0x64 / 0x74` | `V2-32` | 32 | 8 B | `X=v0, Y=v1`, `Z/W` indeterminados (ou masked) |
| `0x65 / 0x75` | `V2-16` | 16 (`USN` sign/zero) | 4 B | `X=ext(v0), Y=ext(v1)` |
| `0x66 / 0x76` | `V2-8` | 8 (`USN` sign/zero) | 2 B | `X=ext(v0), Y=ext(v1)` |
| `0x68 / 0x78` | `V3-32` | 32 | 12 B | `X=v0, Y=v1, Z=v2` (desalinhado em 12 B!) |
| `0x69 / 0x79` | `V3-16` | 16 (`USN` sign/zero) | 6 B | `X=ext(v0), Y=ext(v1), Z=ext(v2)` |
| `0x6A / 0x7A` | `V3-8` | 8 (`USN` sign/zero) | 3 B | `X=ext(v0), Y=ext(v1), Z=ext(v2)` |
| `0x6C / 0x7C` | `V4-32` | 32 | 16 B | Cópia direta 128-bit (`_mm_loadu_si128`) |
| `0x6D / 0x7D` | `V4-16` | 16 (`USN` sign/zero) | 8 B | `_mm_cvtepi16_epi32` / `_mm_cvtepu16_epi32` |
| `0x6E / 0x7E` | `V4-8` | 8 (`USN` sign/zero) | 4 B | `_mm_cvtepi8_epi32` / `_mm_cvtepu8_epi32` |
| `0x6F / 0x7F` | `V4-5` | `5:5:5:1` (16-bit total) | 2 B | `X = bits[4:0]<<3`, `Y = bits[9:5]<<3`, `Z = bits[14:10]<<3`, `W = bit[15]<<7` (ou raw `5:5:5:1` sem shift conforme EE manual: `X=b[4:0], Y=b[9:5], Z=b[14:10], W=b[15]`) |

> **Atenção Crítica de Silício para `V4-5`:** No hardware real do `VIF1`, `UNPACK V4-5` extrai os inteiros **sem shift para 8 bits**: `X = word & 0x1F`, `Y = (word >> 5) & 0x1F`, `Z = (word >> 10) & 0x1F`, `W = (word >> 15) & 0x1` (sempre unsigned, ignorando `USN`). Todo stream `UNPACK` termina alinhado em fronteira de 32 bits (descartando bytes de padding finais).

### 2.2 Implementação C++20 / AVX2 do `VIF1 UNPACK` com `CL/WL`, `MASK`, `MODE` e `TOPS`

```cpp
// src/vif_vu1/vif1_unpack_avx2.cpp
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>

namespace ps2::vif1 {

struct VIF1State {
    uint8_t  cl   = 1;     // STCYCL.CL
    uint8_t  wl   = 1;     // STCYCL.WL
    uint8_t  mode = 0;     // STMOD (0=Normal, 1=Offset, 2=Difference, 3=WriteRow)
    uint32_t mask = 0;     // STMASK (16 campos de 2 bits: 4 ciclos x 4 canais)
    alignas(16) int32_t row[4]{0, 0, 0, 0}; // R0..R3 (STROW)
    alignas(16) int32_t col[4]{0, 0, 0, 0}; // C0..C3 (STCOL)

    uint16_t base   = 0;
    uint16_t offset = 0;
    uint16_t tops   = 0;
    uint16_t top    = 0;
    uint16_t itop   = 0;
    bool     dbf    = false;
};

// Aplica STMOD (adição inteira de 32 bits com R) + STMASK (Data / Row / Col / WriteProtect)
[[gnu::always_inline]] inline void apply_mode_and_mask_qword(
    VIF1State& st,
    __m128i* vu_mem_qwords,
    uint16_t dst_qw,
    uint32_t write_cycle_idx,
    __m128i unpacked_data,
    bool use_mask) noexcept
{
    dst_qw &= 0x3FFu;
    const uint32_t cyc = std::min<uint32_t>(write_cycle_idx, 3u);
    const uint8_t cyc_mask = use_mask ? static_cast<uint8_t>((st.mask >> (cyc * 8u)) & 0xFFu) : 0u;

    __m128i r_vec   = _mm_load_si128(reinterpret_cast<const __m128i*>(st.row));
    const __m128i c_vec = _mm_set1_epi32(st.col[cyc]);
    const __m128i old_mem = _mm_load_si128(&vu_mem_qwords[dst_qw]);

    // Calcula valor de dados após STMOD (aplicado apenas nos canais onde mask == 00b)
    __m128i data_after_mod = unpacked_data;
    if (st.mode == 1u) {
        data_after_mod = _mm_add_epi32(unpacked_data, r_vec);
    } else if (st.mode == 2u) {
        data_after_mod = _mm_add_epi32(unpacked_data, r_vec);
    }

    if (cyc_mask == 0u) [[likely]] {
        // Fast-path (~90% dos unpacks): nenhum canal mascarado!
        _mm_store_si128(&vu_mem_qwords[dst_qw], data_after_mod);
        // Se um snapshot limpo está sendo preparado, invalida shadow_mask no caller!
        if (st.mode == 2u) {
            _mm_store_si128(reinterpret_cast<__m128i*>(st.row), data_after_mod);
        } else if (st.mode == 3u) {
            _mm_store_si128(reinterpret_cast<__m128i*>(st.row), unpacked_data);
        }
        return;
    }

    // Caminho geral por canal para cyc_mask != 0 (0=Data, 1=Row, 2=Col, 3=WriteProtect)
    alignas(16) int32_t d_arr[4], r_arr[4], old_arr[4], out_arr[4];
    _mm_store_si128(reinterpret_cast<__m128i*>(d_arr), data_after_mod);
    _mm_store_si128(reinterpret_cast<__m128i*>(r_arr), r_vec);
    _mm_store_si128(reinterpret_cast<__m128i*>(old_arr), old_mem);

    alignas(16) int32_t raw_arr[4];
    _mm_store_si128(reinterpret_cast<__m128i*>(raw_arr), unpacked_data);

    for (int ch = 0; ch < 4; ++ch) {
        const uint8_t m = (cyc_mask >> (ch * 2)) & 0x3u;
        switch (m) {
            case 0: // Data
                out_arr[ch] = d_arr[ch];
                if (st.mode == 2u) st.row[ch] = d_arr[ch];
                else if (st.mode == 3u) st.row[ch] = raw_arr[ch];
                break;
            case 1: // MaskRow
                out_arr[ch] = r_arr[ch];
                break;
            case 2: // MaskCol
                out_arr[ch] = st.col[cyc];
                break;
            case 3: // WriteProtect
                out_arr[ch] = old_arr[ch];
                break;
        }
    }
    _mm_store_si128(&vu_mem_qwords[dst_qw], _mm_load_si128(reinterpret_cast<const __m128i*>(out_arr)));
}

// Decodifica 1 elemento do stream de entrada para __m128i conforme (vn, vl, usn)
[[gnu::always_inline]] inline const uint8_t* decode_one_vector(
    const uint8_t* src, uint8_t vn, uint8_t vl, bool usn, __m128i& out) noexcept
{
    const uint32_t fmt = (static_cast<uint32_t>(vn) << 2) | vl;
    switch (fmt) {
        case 0x0: { // S-32
            int32_t v; std::memcpy(&v, src, 4);
            out = _mm_set1_epi32(v);
            return src + 4;
        }
        case 0x1: { // S-16
            uint16_t u; std::memcpy(&u, src, 2);
            const int32_t v = usn ? static_cast<int32_t>(u) : static_cast<int32_t>(static_cast<int16_t>(u));
            out = _mm_set1_epi32(v);
            return src + 2;
        }
        case 0x2: { // S-8
            const uint8_t u = *src;
            const int32_t v = usn ? static_cast<int32_t>(u) : static_cast<int32_t>(static_cast<int8_t>(u));
            out = _mm_set1_epi32(v);
            return src + 1;
        }
        case 0x4: { // V2-32
            uint64_t u; std::memcpy(&u, src, 8);
            out = _mm_cvtsi64_si128(static_cast<int64_t>(u));
            return src + 8;
        }
        case 0x5: { // V2-16
            uint32_t u; std::memcpy(&u, src, 4);
            const __m128i raw = _mm_cvtsi32_si128(static_cast<int>(u));
            out = usn ? _mm_cvtepu16_epi32(raw) : _mm_cvtepi16_epi32(raw);
            return src + 4;
        }
        case 0x6: { // V2-8
            uint16_t u; std::memcpy(&u, src, 2);
            const __m128i raw = _mm_cvtsi32_si128(static_cast<int>(u));
            out = usn ? _mm_cvtepu8_epi32(raw) : _mm_cvtepi8_epi32(raw);
            return src + 2;
        }
        case 0x8: { // V3-32 (12 bytes)
            int32_t tmp[4]{0, 0, 0, 0};
            std::memcpy(tmp, src, 12);
            out = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tmp));
            return src + 12;
        }
        case 0x9: { // V3-16 (6 bytes)
            uint8_t tmp[8]{};
            std::memcpy(tmp, src, 6);
            uint64_t u; std::memcpy(&u, tmp, 8);
            const __m128i raw = _mm_cvtsi64_si128(static_cast<int64_t>(u));
            out = usn ? _mm_cvtepu16_epi32(raw) : _mm_cvtepi16_epi32(raw);
            return src + 6;
        }
        case 0xA: { // V3-8 (3 bytes)
            uint8_t tmp[4]{src[0], src[1], src[2], 0};
            uint32_t u; std::memcpy(&u, tmp, 4);
            const __m128i raw = _mm_cvtsi32_si128(static_cast<int>(u));
            out = usn ? _mm_cvtepu8_epi32(raw) : _mm_cvtepi8_epi32(raw);
            return src + 3;
        }
        case 0xC: { // V4-32
            out = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
            return src + 16;
        }
        case 0xD: { // V4-16
            uint64_t u; std::memcpy(&u, src, 8);
            const __m128i raw = _mm_cvtsi64_si128(static_cast<int64_t>(u));
            out = usn ? _mm_cvtepu16_epi32(raw) : _mm_cvtepi16_epi32(raw);
            return src + 8;
        }
        case 0xE: { // V4-8
            uint32_t u; std::memcpy(&u, src, 4);
            const __m128i raw = _mm_cvtsi32_si128(static_cast<int>(u));
            out = usn ? _mm_cvtepu8_epi32(raw) : _mm_cvtepi8_epi32(raw);
            return src + 4;
        }
        case 0xF: { // V4-5 (16-bit 5:5:5:1 unsigned)
            uint16_t w; std::memcpy(&w, src, 2);
            out = _mm_setr_epi32(w & 0x1F, (w >> 5) & 0x1F, (w >> 10) & 0x1F, (w >> 15) & 0x1);
            return src + 2;
        }
        default:
            out = _mm_setzero_si128();
            return src;
    }
}

// Executa um comando VIF1 UNPACK completo (suportando Skipping Write CL>=WL e Filling Write CL<WL)
const uint8_t* execute_vif1_unpack(
    VIF1State& st,
    __m128i* vu_mem_qwords,
    uint64_t* shadow_valid_mask,
    uint32_t vifcode,
    const uint8_t* payload_start) noexcept
{
    const uint8_t  cmd      = static_cast<uint8_t>((vifcode >> 24) & 0x7Fu);
    const bool     use_mask = (cmd & 0x10u) != 0u;
    const uint8_t  vn       = (cmd >> 2) & 0x3u;
    const uint8_t  vl       = cmd & 0x3u;
    const uint32_t num_qw   = ((vifcode >> 16) & 0xFFu) == 0u ? 256u : ((vifcode >> 16) & 0xFFu);
    const uint16_t imm      = static_cast<uint16_t>(vifcode & 0xFFFFu);
    const bool     flg_tops = (imm & 0x8000u) != 0u;
    const bool     usn      = (imm & 0x4000u) != 0u;

    uint16_t dst_addr = ((imm & 0x3FFu) + (flg_tops ? st.tops : 0u)) & 0x3FFu;
    const uint8_t cl = st.cl == 0 ? 1 : st.cl;
    const uint8_t wl = st.wl == 0 ? 1 : st.wl;

    const uint8_t* cur = payload_start;
    __m128i last_vec = _mm_setzero_si128();

    if (cl >= wl) {
        // SKIPPING WRITE: escreve WL quadwords do stream e pula (CL - WL) endereços na VU Mem
        uint32_t written = 0;
        while (written < num_qw) {
            for (uint8_t w = 0; w < wl && written < num_qw; ++w, ++written) {
                cur = decode_one_vector(cur, vn, vl, usn, last_vec);
                const uint16_t a = dst_addr & 0x3FFu;
                shadow_valid_mask[a >> 6] &= ~(1ULL << (a & 63u));
                apply_mode_and_mask_qword(st, vu_mem_qwords, a, w, last_vec, use_mask);
                dst_addr = (dst_addr + 1u) & 0x3FFu;
            }
            if (written < num_qw) {
                dst_addr = (dst_addr + (cl - wl)) & 0x3FFu;
            }
        }
    } else {
        // FILLING WRITE (CL < WL): lê CL vetores do stream e preenche (WL - CL) vetores usando MASK/ROW/COL
        uint32_t written = 0;
        while (written < num_qw) {
            for (uint8_t w = 0; w < wl && written < num_qw; ++w, ++written) {
                if (w < cl) {
                    cur = decode_one_vector(cur, vn, vl, usn, last_vec);
                }
                const uint16_t a = dst_addr & 0x3FFu;
                shadow_valid_mask[a >> 6] &= ~(1ULL << (a & 63u));
                apply_mode_and_mask_qword(st, vu_mem_qwords, a, w, last_vec, use_mask);
                dst_addr = (dst_addr + 1u) & 0x3FFu;
            }
        }
    }

    // Alinha ponteiro de saída na próxima fronteira de 4 bytes (32 bits)
    const std::uintptr_t consumed = static_cast<std::uintptr_t>(cur - payload_start);
    const std::uintptr_t aligned  = (consumed + 3u) & ~std::uintptr_t(3u);
    return payload_start + aligned;
}

} // namespace ps2::vif1
```

## 3. Extrator Automático `MPG` e Recompilador Estático AOT da VU1

### 3.1 Ferramenta Python de Extração Automática e Reconstrução de CFG (`tools/vu1_aot_compiler/mpg_extractor.py`)

O agente deve implementar este extrator para varrer tanto arquivos ELF/dados do disco quanto dumps binários de `VIF1` gerados no primeiro boot do jogo, reconstruindo a imagem de `16 KiB` da `Micro Mem`, descobrindo blocos básicos alcançáveis com *delay slots* e gerando a tabela de manifesto `vu1_manifest.json` + esqueletos C++20.

```python
#!/usr/bin/env python3
"""
Extrator de microprogramas VU1 via streams VIF1 (MPG + MSCAL/MSCNT) e reconstrutor de CFG.
Gera manifesto JSON + stubs C++20 indexados por hash FNV1a/XXH3 das instruções alcançáveis.
"""
from __future__ import annotations
import dataclasses
import hashlib
import json
import pathlib
import struct
from typing import Dict, List, Set, Tuple

UPPER_OP_NAMES = {
    0x00: "ADDx", 0x01: "ADDy", 0x02: "ADDz", 0x03: "ADDw",
    0x04: "SUBx", 0x05: "SUBy", 0x06: "SUBz", 0x07: "SUBw",
    0x08: "MADDx", 0x09: "MADDy", 0x0A: "MADDz", 0x0B: "MADDw",
    0x18: "MULx", 0x19: "MULy", 0x1A: "MULz", 0x1B: "MULw",
    0x1C: "MULq", 0x1D: "MAXi", 0x1E: "MULi", 0x1F: "MINIi",
    0x20: "ADDq", 0x22: "ADDi", 0x28: "ADD",  0x2A: "MUL",
    0x2C: "SUB",  0x2F: "NOP",
}

@dataclasses.dataclass
class VliwInst:
    pc: int
    raw64: int
    upper: int
    lower: int
    i_bit: bool
    e_bit: bool
    m_bit: bool
    is_branch: bool
    branch_target: int | None
    is_indirect_branch: bool

def decode_vliw(pc: int, raw64: int) -> VliwInst:
    upper = (raw64 >> 32) & 0xFFFFFFFF
    lower = raw64 & 0xFFFFFFFF
    i_bit = bool((upper >> 31) & 1)
    e_bit = bool((upper >> 30) & 1)
    m_bit = bool((upper >> 29) & 1)

    is_branch = False
    is_indirect = False
    target: int | None = None

    if not i_bit:
        # No ISA Lower da VU1, opcodes de branch residem em bits [31:25] == 0x20..0x2F (formato branch)
        top7 = (lower >> 25) & 0x7F
        if top7 in (0x20, 0x21, 0x28, 0x29, 0x2A, 0x2B, 0x2C, 0x2D, 0x2E, 0x2F):
            is_branch = True
            imm11 = lower & 0x7FF
            if imm11 & 0x400:
                imm11 -= 0x800
            # Alvo relativo a PC + 1 em palavras de 64 bits (wrap em 2048 instruções na VU1)
            target = (pc + 1 + imm11) & 0x7FF
        elif top7 in (0x24, 0x25):  # JR / JALR
            is_branch = True
            is_indirect = True

    return VliwInst(
        pc=pc, raw64=raw64, upper=upper, lower=lower,
        i_bit=i_bit, e_bit=e_bit, m_bit=m_bit,
        is_branch=is_branch, branch_target=target, is_indirect_branch=is_indirect,
    )

def extract_reachable_cfg(micro_mem_u64: List[int], entry_pc: int) -> Tuple[Set[int], Set[int]]:
    """
    Percorre instruções alcançáveis respeitando obrigatoriamente 1 delay slot após branches e E-bit.
    Retorna (conjunto de PCs alcançáveis, conjunto de líderes de BasicBlock).
    """
    visited: Set[int] = set()
    leaders: Set[int] = {entry_pc & 0x7FF}
    worklist: List[int] = [entry_pc & 0x7FF]

    while worklist:
        pc = worklist.pop()
        while pc not in visited:
            visited.add(pc)
            inst = decode_vliw(pc, micro_mem_u64[pc])
            delay_pc = (pc + 1) & 0x7FF

            if inst.e_bit:
                # E-bit executa o delay slot (PC + 1) e encerra o microprograma
                visited.add(delay_pc)
                break

            if inst.is_branch:
                visited.add(delay_pc)
                fallthrough_pc = (pc + 2) & 0x7FF
                leaders.add(fallthrough_pc)
                if inst.branch_target is not None:
                    leaders.add(inst.branch_target)
                    if inst.branch_target not in visited:
                        worklist.append(inst.branch_target)
                # Para branches condicionais, continua no fallthrough; B/BAL incondicionais (0x20/0x21) param
                top7 = (inst.lower >> 25) & 0x7F
                if top7 not in (0x20, 0x21) and not inst.is_indirect_branch:
                    if fallthrough_pc not in visited:
                        worklist.append(fallthrough_pc)
                break

            pc = delay_pc

    return visited, leaders

def scan_vif1_stream(stream: bytes) -> Dict[str, dict]:
    """
    Simula comandos VIF1 MPG e MSCAL/MSCNT em um dump de stream VIF1 para descobrir todos os kernels VU1.
    """
    micro_mem = [0] * 2048
    discovered: Dict[str, dict] = {}
    pos = 0
    n = len(stream)
    last_entry_pc = 0

    while pos + 4 <= n:
        (vifcode,) = struct.unpack_from("<I", stream, pos)
        pos += 4
        cmd = (vifcode >> 24) & 0x7F
        num = (vifcode >> 16) & 0xFF
        imm = vifcode & 0xFFFF

        if cmd == 0x4A:  # MPG: carrega microcódigo na Micro Mem
            count = 256 if num == 0 else num
            dst_pc = imm & 0x7FF
            byte_len = count * 8
            if pos + byte_len > n:
                break
            for i in range(count):
                (w64,) = struct.unpack_from("<Q", stream, pos + i * 8)
                micro_mem[(dst_pc + i) & 0x7FF] = w64
            pos += byte_len
        elif cmd in (0x14, 0x15, 0x17):  # MSCAL (0x14), MSCALF (0x15), MSCNT (0x17)
            entry_pc = last_entry_pc if cmd == 0x17 else (imm & 0x7FF)
            last_entry_pc = entry_pc
            reachable, leaders = extract_reachable_cfg(micro_mem, entry_pc)
            ordered_pcs = sorted(reachable)
            h = hashlib.blake2b(digest_size=8)
            h.update(struct.pack("<H", entry_pc))
            for rpc in ordered_pcs:
                h.update(struct.pack("<HQ", rpc, micro_mem[rpc]))
            prog_key = h.hexdigest()
            if prog_key not in discovered:
                discovered[prog_key] = {
                    "hash": f"0x{prog_key}",
                    "entry_pc": entry_pc,
                    "instruction_count": len(ordered_pcs),
                    "leaders": sorted(leaders),
                    "instructions": [[rpc, f"0x{micro_mem[rpc]:016x}"] for rpc in ordered_pcs],
                }
        elif (cmd & 0x60) == 0x60:  # UNPACK: avança payload (modo simplificado p/ dumps puros de MPG)
            break

    return discovered

if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 3:
        data = pathlib.Path(sys.argv[1]).read_bytes()
        progs = scan_vif1_stream(data)
        pathlib.Path(sys.argv[2]).write_text(json.dumps(progs, indent=2), encoding="utf-8")
```

### 3.2 Regras Mandatórias do Gerador C++20/AVX2 da VU1 (`vu1_cpp_emitter.cpp`)

Ao transformar cada entrada do manifesto JSON em uma função C++20 `vu1_prog_<hash>_pc<entry>(VU1Context& ctx)`, o agente deve aplicar os 6 passes abaixo:

1. **Resolução Intra-Ciclo (Upper vs Lower + `I-bit`):**
   * Se `i_bit == 1`: A instrução Lower **não** é executada como código; `std::bit_cast<float>(lower_u32)` é atribuído a `reg_I` **depois** da execução da instrução Upper do mesmo par (logo, uma `MULi` ou `ADDi` no mesmo PC usa o `reg_I` antigo!).
   * Se `i_bit == 0` e tanto Upper quanto Lower escrevem no mesmo registrador `VF[d]` (`d != 0`): avalie ambas usando os valores de entrada do início do ciclo, grave o resultado da Lower e sobreponha os canais da máscara `dest` da Upper com `_mm_blend_ps` (a Upper tem prioridade de escrita no hardware).
2. **Hazard `IALU` → Branch Condicional (`VI` Delay):**
   * Verifique se a instrução em `PC - 1` escreve em `VI[k]` usando ALU inteira (`IADD`, `ISUB`, `IADDI`, `IAND`, `IOR`) e se `PC` é `IBEQ`, `IBNE`, `IBLTZ`, `IBGTZ`, `IBLEZ` ou `IBGEZ` lendo `VI[k]`.
   * Quando verdadeiro, salve `const uint16_t vi_pre_hazard = vi[k];` antes da `IALU` de `PC - 1` e use `vi_pre_hazard` na comparação do branch em `PC`. (Nota: se `PC - 1` escreveu em `VI[k]` via `ILW`/`ILWR`/`MFIR`/`FCAND`, o hardware faz stall normal e usa o valor novo!).
3. **Relógio Estático de Ciclos (`FMAC` 4 ciclos, `DIV/SQRT` 7 ciclos, `RSQRT` 13 ciclos):**
   * Simule `vf_ready[32][4]` em cada bloco básico. Sempre que uma instrução ler um canal `c` de `VF[s]` com `vf_ready[s][c] > cycle`, avance `cycle = vf_ready[s][c]`.
   * Esse avanço de `cycle` determina exatamente quando `q_pending` (de `DIV`/`SQRT`/`RSQRT`) se torna `q_active`, e quando os eventos das filas de 4 ciclos de `MAC`, `STATUS` e `CLIP` ficam visíveis a `FMxxx`, `FSxxx` e `FCxxx`.
4. **Dead-Flag Elimination (`MAC` / `STATUS` / `CLIP`):**
   * Faça análise *backward* no CFG: marque `needs_mac`, `needs_status` e `needs_clip` **somente** nas instruções Upper que alimentam uma leitura Lower 4 ciclos à frente. Instruções sem consumidores de flags emitem exclusivamente intrínsecos SIMD puros.
5. **Propagação da Sombra `float32` Pré-`FTOI4`:**
   * Toda instrução `FTOI4.mask vf[d], vf[s]` gera `vf[d] = blend(vf[d], vu_ftoi4(vf[s]), mask)` **e** atualiza `vf_shadow[d] = blend(vf_shadow[d], vf[s], mask)`, ativando `reg_has_shadow[d] = true` (desde que `mask` cubra `XYZ`).
   * Escritas que alteram apenas o canal `W` de `vf[d]` (como `MFIR.w` ou `MOVE.w` inserindo o bit `ADC = 0x8000`) **não** limpam `reg_has_shadow[d]`.
   * Ao executar `SQ` / `SQI` / `SQD` de `vf[d]` para `addr`: se `reg_has_shadow[d]` estiver ativo, chame `vu_store_shadow_ftoi4(ctx, addr, vf[d], vf_shadow[d])`; caso contrário, chame `vu_store_plain(ctx, addr, vf[d])`.
6. **Paralelismo Multi-Core de `MSCAL` (`Stateless Batch Detection`):**
   * Se a análise de *liveness* de entrada do microprograma provar que nenhum registrador `VF01..VF31` ou `VI01..VI15` é lido antes de ser inicializado (exceto `VF00`, `XTOP` e `XITOP`), marque o kernel no registro AOT com `KernelFlags::StatelessParallel`. O `VIF1` pode então copiar a janela de constantes + o buffer `TOP` para um `VU1Context` do pool e executá-lo em qualquer Worker Thread AVX2 simultaneamente a outros `MSCAL`.

## 4. Page/Block Tracker dos 4 MiB de eDRAM e Compute Shaders de VRAM

Os 4 MiB de eDRAM do GS possuem **512 páginas** de 8 KiB, cada uma dividida em **32 blocos** de 256 bytes (`16.384` blocos totais). Diferentes formatos de pixel (`PSM`) organizam colunas e blocos com *Z-order swizzling* distinto, permitindo *aliasing* direto na memória.

### 4.1 Mapeamento de Páginas e Blocos por Formato (`PSM`)

| Formato (`PSM`) | Código | Bits/Pixel | Dimensão da Página (8 KiB) | Dimensão do Bloco (256 B) | Uso Típico |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `PSMCT32` / `PSMZ32` | `0x00 / 0x30` | 32 | $64 \times 32$ px | $8 \times 8$ px | Framebuffer RGBA8, Texturas RGBA, Z32 |
| `PSMCT24` / `PSMZ24` | `0x01 / 0x31` | 24 (em 32) | $64 \times 32$ px | $8 \times 8$ px | RGB8 (bits 24..31 intocados!), Z24 |
| `PSMCT16` / `PSMCT16S` | `0x02 / 0x0A` | 16 | $64 \times 64$ px | $16 \times 8$ px | Framebuffer/Textura RGBA5551 |
| `PSMT8` | `0x13` | 8 | $128 \times 64$ px | $16 \times 16$ px | Textura indexada 256 cores (`CLUT`) |
| `PSMT4` | `0x14` | 4 | $128 \times 128$ px | $32 \times 16$ px | Textura indexada 16 cores (`CLUT`) |
| `PSMT8H` | `0x1B` | 8 (bits 24..31) | $64 \times 32$ px | $8 \times 8$ px | Canal Alpha superior de uma página `PSMCT32` |
| `PSMT4HL` / `PSMT4HH` | `0x24 / 0x2C` | 4 (em bits 24..31) | $64 \times 32$ px | $8 \times 8$ px | Nibbles superiores de `PSMCT32` / `PSMZ24` |

### 4.2 Algoritmo do `VramBlockTracker` para Eliminação de Barreiras Vulkan

```cpp
// include/gs_vk/vram_page_tracker.hpp
#pragma once
#include <array>
#include <bitset>
#include <cstdint>

namespace ps2::gs {

class VramBlockTracker {
public:
    static constexpr std::size_t kTotalBlocks = 16384; // 4 MiB / 256 bytes

private:
    // Blocos modificados pela CPU/DMA pendentes de upload via Compute Swizzle
    std::bitset<kTotalBlocks> pending_dma_write_{};
    // Blocos modificados como Render Target (FRAME_1/2 ou ZBUF_1/2) no Render Pass atual
    std::bitset<kTotalBlocks> active_rt_write_{};
    // Blocos lidos como Textura ou CLUT (TEX0_1/2) no Render Pass atual
    std::bitset<kTotalBlocks> active_tex_read_{};
    // Versão monotônica por página de 8 KiB (512 páginas) para invalidação O(1) do Texture Cache
    std::array<uint64_t, 512> page_epoch_{};
    uint64_t current_epoch_ = 1;

public:
    struct BlockRange { uint16_t first_block; uint16_t block_count; };

    // Retorna true se um novo draw ou transfer exigir fechar o Render Pass atual (Flush + Barrier)
    [[nodiscard]] bool check_draw_hazard(BlockRange tex_range, BlockRange clut_range, BlockRange rt_range) const noexcept {
        // 1) Read-After-Write: Textura ou CLUT lê blocos onde o Render Pass atual desenhou!
        for (uint16_t b = 0; b < tex_range.block_count; ++b) {
            const uint16_t idx = (tex_range.first_block + b) & 0x3FFFu;
            if (active_rt_write_.test(idx) || pending_dma_write_.test(idx)) return true;
        }
        for (uint16_t b = 0; b < clut_range.block_count; ++b) {
            const uint16_t idx = (clut_range.first_block + b) & 0x3FFFu;
            if (active_rt_write_.test(idx) || pending_dma_write_.test(idx)) return true;
        }
        // 2) Write-After-Read: Novo Render Target escreve sobre blocos já amostrados como textura no batch!
        for (uint16_t b = 0; b < rt_range.block_count; ++b) {
            const uint16_t idx = (rt_range.first_block + b) & 0x3FFFu;
            if (active_tex_read_.test(idx)) return true;
        }
        return false;
    }

    void record_draw(BlockRange tex_range, BlockRange clut_range, BlockRange rt_range) noexcept {
        for (uint16_t b = 0; b < tex_range.block_count; ++b)
            active_tex_read_.set((tex_range.first_block + b) & 0x3FFFu);
        for (uint16_t b = 0; b < clut_range.block_count; ++b)
            active_tex_read_.set((clut_range.first_block + b) & 0x3FFFu);
        for (uint16_t b = 0; b < rt_range.block_count; ++b) {
            const uint16_t idx = (rt_range.first_block + b) & 0x3FFFu;
            active_rt_write_.set(idx);
            page_epoch_[idx >> 5] = current_epoch_;
        }
    }

    void flush_batch() noexcept {
        pending_dma_write_.reset();
        active_rt_write_.reset();
        active_tex_read_.reset();
        ++current_epoch_;
    }

    [[nodiscard]] uint64_t page_version(uint16_t page_idx) const noexcept {
        return page_epoch_[page_idx & 0x1FFu];
    }
};

} // namespace ps2::gs
```

### 4.3 Compute Shader de Unswizzle + Decodificação de `CLUT` (`src/gs_vk/shaders/gs_unswizzle_clut.comp`)

```glsl
#version 460
#extension GL_EXT_shader_explicit_arithmetic_types_int8  : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_scalar_block_layout                    : require

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

// VRAM canônica de 4 MiB vista simultaneamente como palavras de 32 bits e bytes (aliasing SSBO)
layout(set = 0, binding = 0, scalar) readonly buffer GsVramU32 { uint vram_u32[]; };
layout(set = 0, binding = 0, scalar) readonly buffer GsVramU8  { uint8_t vram_u8[]; };
layout(set = 0, binding = 1, rgba8)  writeonly uniform image2D out_tex;

layout(push_constant) uniform UnswizzlePC {
    uint tbp0;       // Base pointer em blocos de 256 bytes (0..16383)
    uint tbw;        // Texture buffer width em múltiplos de 64 pixels
    uint psm;        // Formato da textura (0x00=PSMCT32, 0x13=PSMT8, 0x14=PSMT4, 0x1B=PSMT8H)
    uint cbp;        // CLUT base pointer em blocos de 256 bytes
    uint cpsm;       // Formato da CLUT (0x00=PSMCT32, 0x02=PSMCT16)
    uint csm;        // CLUT storage mode (0=CSM1 swizzled, 1=CSM2 linear)
    uint csa;        // CLUT entry offset (em múltiplos de 16 entradas)
    uint tex_aem_ta; // Bits [7:0]=TA0, [15:8]=TA1, [16]=AEM (expansão de alpha 16->32 bit)
    uint width;
    uint height;
} pc;

// Tabela de blocos PSMCT32 dentro de uma página 64x32 (8x4 blocos de 8x8 pixels)
const uint kBlock32[32] = uint[32](
     0,  1,  4,  5, 16, 17, 20, 21,
     2,  3,  6,  7, 18, 19, 22, 23,
     8,  9, 12, 13, 24, 25, 28, 29,
    10, 11, 14, 15, 26, 27, 30, 31
);

// Endereço de palavra de 32 bits na VRAM de 4 MiB para PSMCT32
uint addr_psmct32(uint base_block, uint pitch_pages, uint x, uint y) {
    uint page_x = x >> 6;
    uint page_y = y >> 5;
    uint page   = (base_block >> 5) + page_y * pitch_pages + page_x;
    uint bx     = (x >> 3) & 7u;
    uint by     = (y >> 3) & 3u;
    uint blk    = ((base_block & 31u) + kBlock32[by * 8u + bx]) & 31u;
    uint cx     = x & 7u;
    uint cy     = y & 7u;
    // Coluna dentro do bloco 8x8 (4 colunas de 8x2 pixels)
    uint word_in_blk = ((cy >> 1) << 4) + ((cy & 1u) << 3) + cx; // Simplificado linear p/ layout GS
    return ((page << 11) + (blk << 6) + word_in_blk) & 0xFFFFFu;
}

vec4 unpack_rgba32(uint raw) {
    // Atenção: mantemos alpha bruto [0..255] normalizado em [0..1]; o shader do GS multiplica por 255/128!
    return vec4(
        float(raw & 0xFFu),
        float((raw >> 8) & 0xFFu),
        float((raw >> 16) & 0xFFu),
        float((raw >> 24) & 0xFFu)
    ) * (1.0 / 255.0);
}

vec4 lookup_clut(uint idx) {
    // No modo CSM1 para PSMT8, os índices 8..15 e 16..23 de cada bloco de 32 cores são trocados!
    uint swz_idx = (pc.csm == 0u && pc.psm == 0x13u && ((idx & 0x18u) == 0x08u || (idx & 0x18u) == 0x10u))
                   ? (idx ^ 0x18u) : idx;
    uint entry = (pc.csa * 16u + swz_idx) & 0xFFu;
    uint cx = entry & 7u;
    uint cy = entry >> 3;
    uint raw = vram_u32[addr_psmct32(pc.cbp, 1u, cx, cy)];
    return unpack_rgba32(raw);
}

void main() {
    uvec2 gid = gl_GlobalInvocationID.xy;
    if (gid.x >= pc.width || gid.y >= pc.height) return;

    vec4 color = vec4(0.0);
    if (pc.psm == 0x00u) { // PSMCT32
        uint w = vram_u32[addr_psmct32(pc.tbp0, max(pc.tbw, 1u), gid.x, gid.y)];
        color = unpack_rgba32(w);
    } else if (pc.psm == 0x1Bu) { // PSMT8H (lê os 8 bits superiores de uma superfície PSMCT32!)
        uint w = vram_u32[addr_psmct32(pc.tbp0, max(pc.tbw, 1u), gid.x, gid.y)];
        color = lookup_clut((w >> 24) & 0xFFu);
    } else if (pc.psm == 0x13u) { // PSMT8
        uint page_x = gid.x >> 7;
        uint page_y = gid.y >> 6;
        uint page   = (pc.tbp0 >> 5) + page_y * max(pc.tbw >> 1, 1u) + page_x;
        uint byte_ofs = ((page << 13) + ((gid.y & 63u) << 7) + (gid.x & 127u)) & 0x3FFFFFu;
        uint idx = uint(vram_u8[byte_ofs]);
        color = lookup_clut(idx);
    }

    imageStore(out_tex, ivec2(gid), color);
}
```

## 5. Renderer Vulkan 1.3 Bindless + Buffer Device Address + Fragment Shader Interlock (ROV)

### 5.1 Layout C++ / GLSL para Uber-Batching sem Descriptor Sets por Draw

Todos os vértices expandidos pelo parser `XGKICK` (PATH 1) e pelos pacotes `GIF` diretos (PATH 2/3) são gravados em um *Resizable BAR Ring Buffer* (`VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT`). Cada sub-batch com estado distinto de textura/alpha do GS adiciona apenas uma struct `GsPrimitiveState` de 64 bytes em um `SSBO` acessado por **Buffer Device Address (`BDA`)**, permitindo agrupar centenas de objetos em um único `vkCmdDrawIndexedIndirect`!

```cpp
// include/gs_vk/vk_gs_renderer.hpp (Estruturas compartilhadas CPU <-> GPU)
#pragma once
#include <cstdint>

namespace ps2::gs_vk {

// Vértice de 32 bytes alimentado diretamente pelos floats pré-FTOI4 da sombra da VU1!
struct alignas(16) GsVertexHighRes {
    float    pos_xy[2];   // Coordenadas de janela GS em pixels float32 (pré-FTOI4 ou XYZ2/16.0f)
    float    pos_z;       // Profundidade float32 (ou uint32 convertido com precisão preservada)
    float    q;           // STQ.Q (para projeção perspectiva de textura S/Q, T/Q)
    float    st[2];       // Coordenadas S, T (ou U/16.0f, V/16.0f normalizadas pela dimensão TEX0)
    uint32_t rgba;        // R8G8B8A8 (onde Alpha 0x80 == 1.0 no GS!)
    uint32_t fog_flags;   // Bits [7:0] = Fog, Bit 8 = IIP (0=Flat, 1=Gouraud), Bit 9 = UseUV
};
static_assert(sizeof(GsVertexHighRes) == 32);

// Estado por sub-batch indexado via gl_BaseInstance através de Buffer Device Address (64 bytes)
struct alignas(16) GsPrimitiveState {
    float    xyoffset[2];     // XYOFFSET_1 em pixels (ex.: 2048.0f - half_width)
    float    rt_inv_size[2];  // 1.0f / largura_fb, 1.0f / altura_fb
    float    tex_inv_size[2]; // 1.0f / largura_tex, 1.0f / altura_tex
    uint32_t clamp_region[4]; // MINU, MAXU, MINV, MAXV (para modos Region Clamp / Region Repeat)

    uint32_t tex_bindless_id; // Índice em g_BindlessTextures[]
    uint32_t sampler_id;      // Índice em g_Samplers[] (Nearest/Linear)
    uint32_t gs_flags;        // Empacotamento bit-a-bit de TFX, TCC, TME, FGE, ABE, PABE, FBA, COLCLAMP
    uint32_t alpha_reg;       // Bits [1:0]=A, [3:2]=B, [5:4]=C, [7:6]=D, [15:8]=FIX (ALPHA_1)

    uint32_t test_reg;        // Bits [0]=ATE, [3:1]=ATST, [11:4]=AREF, [13:12]=AFAIL, [14]=DATE, [15]=DATM, [16]=ZTE, [18:17]=ZTST
    uint32_t fb_mask;         // FRAME_1.FBMSK (máscara de bits por canal no framebuffer!)
    uint32_t fog_color_rgb;   // FOGCOL
    uint32_t recomp_tag;      // Semantic Tag (0=Default, 1=UI_2D, 2=World_3D_Widescreen, 3=Shadow)
};
static_assert(sizeof(GsPrimitiveState) == 80);

} // namespace ps2::gs_vk
```

### 5.2 Vertex Shader com Suporte a Floats Pré-`FTOI4` e Widescreen Recomp-Aware (`gs_uber.vert`)

```glsl
#version 460
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require

struct GsPrimitiveState {
    vec2  xyoffset;
    vec2  rt_inv_size;
    vec2  tex_inv_size;
    uvec4 clamp_region;
    uint  tex_bindless_id;
    uint  sampler_id;
    uint  gs_flags;
    uint  alpha_reg;
    uint  test_reg;
    uint  fb_mask;
    uint  fog_color_rgb;
    uint  recomp_tag;
};

layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer StateBuffer {
    GsPrimitiveState states[];
};

layout(push_constant, scalar) uniform DrawPC {
    StateBuffer state_buf;
    float       upscale_factor;    // Ex.: 6.0 para 4K
    float       widescreen_aspect; // Ex.: 0.75 (4:3 / 16:9) aplicado apenas quando recomp_tag == 2
} pc;

layout(location = 0) in vec2  in_pos_xy;
layout(location = 1) in float in_pos_z;
layout(location = 2) in float in_q;
layout(location = 3) in vec2  in_st;
layout(location = 4) in uint  in_rgba;
layout(location = 5) in uint  in_fog_flags;

layout(location = 0) out      vec3 v_stq;
layout(location = 1) out      vec4 v_color_gouraud;
layout(location = 2) flat out vec4 v_color_flat;
layout(location = 3) out      float v_fog;
layout(location = 4) flat out uint v_state_idx;
layout(location = 5) flat out uint v_iip;
layout(location = 6) out      float v_depth_f32;

void main() {
    const uint s_idx = uint(gl_BaseInstance);
    const GsPrimitiveState st = pc.state_buf.states[s_idx];

    // Converte coordenada de janela GS (subtraindo XYOFFSET) para pixels do framebuffer
    vec2 fb_px = in_pos_xy - st.xyoffset;

    // Se marcado pelo Recomp como Geometria 3D de Mundo (recomp_tag == 2), aplica Widescreen limpo no centro!
    if (st.recomp_tag == 2u) {
        float half_w = 0.5 / st.rt_inv_size.x;
        fb_px.x = (fb_px.x - half_w) * pc.widescreen_aspect + half_w;
    }

    vec2 ndc_xy = (fb_px * st.rt_inv_size) * 2.0 - 1.0;
    // Normaliza Z (24-bit ou 32-bit conforme ZBUF) em [0.0, 1.0] para Vulkan (Reversed-Z compatível com GEQUAL do PS2)
    float norm_z = clamp(in_pos_z * (1.0 / 16777215.0), 0.0, 1.0);

    gl_Position = vec4(ndc_xy, norm_z, 1.0);

    vec4 col = vec4(
        float(in_rgba & 0xFFu),
        float((in_rgba >> 8) & 0xFFu),
        float((in_rgba >> 16) & 0xFFu),
        float((in_rgba >> 24) & 0xFFu)
    ); // Mantido em escala inteira [0.0 .. 255.0] para aritmética exata 0x80 do GS!

    v_stq           = vec3(in_st, in_q);
    v_color_gouraud = col;
    v_color_flat    = col;
    v_fog           = float(in_fog_flags & 0xFFu);
    v_state_idx     = s_idx;
    v_iip           = (in_fog_flags >> 8) & 1u;
    v_depth_f32     = in_pos_z;
}
```

### 5.3 Fragment Shader Completo com Bindless + `VK_EXT_fragment_shader_interlock` (`gs_interlock_rov.frag`)

Este shader implementa **em uma única passada e zero barreiras entre primitivas** todos os casos difíceis do GS: `TFX` (`MODULATE`, `DECAL`, `HIGHLIGHT`, `HIGHLIGHT2`) com `0x80 = 1.0`, `ATST` + descarte parcial `AFAIL` (`KEEP`, `FB_ONLY`, `ZB_ONLY`, `RGB_ONLY`), `DATE` (*Destination Alpha Test*), `PABE` (*Per-Pixel Conditional Blending*), fórmula de blending `(A - B) * C >> 7 + D` com *Color Wrapping* vs *Clamping* (`COLCLAMP`), `FBA` (*Alpha Correction OR 0x80*) e máscara bit-a-bit de framebuffer (`FBMSK`)!

```glsl
#version 460
#extension GL_EXT_nonuniform_qualifier        : require
#extension GL_EXT_buffer_reference2           : require
#extension GL_EXT_scalar_block_layout         : require
#extension GL_ARB_fragment_shader_interlock   : require

// Garante execução dos blocos críticos na ordem estrita de submissão das primitivas no mesmo pixel!
layout(pixel_interlock_ordered) in;

struct GsPrimitiveState {
    vec2  xyoffset;
    vec2  rt_inv_size;
    vec2  tex_inv_size;
    uvec4 clamp_region;
    uint  tex_bindless_id;
    uint  sampler_id;
    uint  gs_flags;
    uint  alpha_reg;
    uint  test_reg;
    uint  fb_mask;
    uint  fog_color_rgb;
    uint  recomp_tag;
};

layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer StateBuffer {
    GsPrimitiveState states[];
};

layout(push_constant, scalar) uniform DrawPC {
    StateBuffer state_buf;
    float       upscale_factor;
    float       widescreen_aspect;
} pc;

// Tabela Global Bindless (Set 0)
layout(set = 0, binding = 0) uniform texture2D g_Textures[];
layout(set = 0, binding = 1) uniform sampler   g_Samplers[];

// Alvos de Cor e Profundidade do Framebuffer Upscaled acessados atomicamente sob Interlock (Set 1)
layout(set = 1, binding = 0, r32ui) coherent uniform uimage2D u_ColorFB;
layout(set = 1, binding = 1, r32ui) coherent uniform uimage2D u_DepthZB;

layout(location = 0) in      vec3  v_stq;
layout(location = 1) in      vec4  v_color_gouraud;
layout(location = 2) flat in vec4  v_color_flat;
layout(location = 3) in      float v_fog;
layout(location = 4) flat in uint  v_state_idx;
layout(location = 5) flat in uint  v_iip;
layout(location = 6) in      float v_depth_f32;

// Bits empacotados em gs_flags:
// [1:0]=TFX, [2]=TCC, [3]=TME, [4]=FGE, [5]=ABE, [6]=PABE, [7]=FBA, [8]=COLCLAMP, [9]=ZMSK
uvec4 unpack_u8x4(uint v) {
    return uvec4(v & 0xFFu, (v >> 8) & 0xFFu, (v >> 16) & 0xFFu, (v >> 24) & 0xFFu);
}

uint pack_u8x4(uvec4 c) {
    return (c.r & 0xFFu) | ((c.g & 0xFFu) << 8) | ((c.b & 0xFFu) << 16) | ((c.a & 0xFFu) << 24);
}

bool eval_alpha_test(uint atst, uint a, uint aref) {
    switch (atst) {
        case 0u: return false;       // NEVER
        case 1u: return true;        // ALWAYS
        case 2u: return a <  aref;   // LESS
        case 3u: return a <= aref;   // LEQUAL
        case 4u: return a == aref;   // EQUAL
        case 5u: return a >= aref;   // GEQUAL
        case 6u: return a >  aref;   // GREATER
        case 7u: return a != aref;   // NOTEQUAL
    }
    return true;
}

bool eval_z_test(uint ztst, uint z_src, uint z_dst) {
    switch (ztst) {
        case 0u: return false;          // NEVER
        case 1u: return true;           // ALWAYS
        case 2u: return z_src >= z_dst; // GEQUAL (padrão PS2!)
        case 3u: return z_src >  z_dst; // GREATER
    }
    return true;
}

void main() {
    const GsPrimitiveState st = pc.state_buf.states[v_state_idx];
    const vec4 vtx_f = (v_iip != 0u) ? v_color_gouraud : v_color_flat;
    ivec4 Cv = ivec4(clamp(vtx_f + 0.5, 0.0, 255.0));

    const uint tfx      = st.gs_flags & 3u;
    const bool tcc      = ((st.gs_flags >> 2) & 1u) != 0u;
    const bool tme      = ((st.gs_flags >> 3) & 1u) != 0u;
    const bool fge      = ((st.gs_flags >> 4) & 1u) != 0u;
    const bool abe      = ((st.gs_flags >> 5) & 1u) != 0u;
    const bool pabe     = ((st.gs_flags >> 6) & 1u) != 0u;
    const bool fba      = ((st.gs_flags >> 7) & 1u) != 0u;
    const bool colclamp = ((st.gs_flags >> 8) & 1u) != 0u;
    const bool zmsk     = ((st.gs_flags >> 9) & 1u) != 0u;

    // 1) Amostragem Bindless + Combinador de Ciclo Único do GS (escala 0x80 = 1.0 -> >> 7)
    ivec4 Cs = Cv;
    if (tme) {
        float inv_q = (v_stq.z != 0.0) ? (1.0 / v_stq.z) : 1.0;
        vec2 uv = v_stq.xy * inv_q;
        vec4 tex_sample = texture(
            nonuniformEXT(sampler2D(g_Textures[st.tex_bindless_id], g_Samplers[st.sampler_id])),
            uv
        );
        ivec4 Ct = ivec4(floor(tex_sample * 255.0 + 0.5));

        if (tfx == 0u) { // MODULATE: (Ct * Cv) >> 7
            Cs.rgb = min((Ct.rgb * Cv.rgb) >> 7, ivec3(255));
            Cs.a   = tcc ? min((Ct.a * Cv.a) >> 7, 255) : Cv.a;
        } else if (tfx == 1u) { // DECAL
            Cs.rgb = Ct.rgb;
            Cs.a   = tcc ? Ct.a : Cv.a;
        } else if (tfx == 2u) { // HIGHLIGHT
            Cs.rgb = min(((Ct.rgb * Cv.rgb) >> 7) + Cv.aaa, ivec3(255));
            Cs.a   = tcc ? min(Cv.a + Ct.a, 255) : Cv.a;
        } else { // HIGHLIGHT2
            Cs.rgb = min(((Ct.rgb * Cv.rgb) >> 7) + Cv.aaa, ivec3(255));
            Cs.a   = tcc ? Ct.a : Cv.a;
        }
    }

    // 2) Fog do GS: ((Cs * F) + FogCol * (256 - F)) >> 8
    if (fge) {
        int f = int(clamp(v_fog, 0.0, 255.0));
        ivec3 fcol = ivec3(unpack_u8x4(st.fog_color_rgb).rgb);
        Cs.rgb = ((Cs.rgb * f) + fcol * (256 - f)) >> 8;
    }

    // 3) Alpha Test e determinação de máscara de escrita parcial (AFAIL)
    const bool ate   = (st.test_reg & 1u) != 0u;
    const uint atst  = (st.test_reg >> 1) & 7u;
    const uint aref  = (st.test_reg >> 4) & 0xFFu;
    const uint afail = (st.test_reg >> 12) & 3u;
    const bool date  = ((st.test_reg >> 14) & 1u) != 0u;
    const uint datm  = (st.test_reg >> 15) & 1u;
    const uint ztst  = (st.test_reg >> 17) & 3u;

    bool write_rgb = true;
    bool write_a   = true;
    bool write_z   = !zmsk;

    if (ate && !eval_alpha_test(atst, uint(Cs.a), aref)) {
        if (afail == 0u) {        // KEEP: descarta tudo imediatamente antes do Interlock!
            discard;
        } else if (afail == 1u) { // FB_ONLY: grava framebuffer, suprime Z!
            write_z = false;
        } else if (afail == 2u) { // ZB_ONLY: grava Z, suprime framebuffer!
            write_rgb = false;
            write_a   = false;
        } else {                  // RGB_ONLY: grava apenas RGB, suprime Alpha e Z!
            write_a = false;
            write_z = false;
        }
    }

    const ivec2 px_coord = ivec2(gl_FragCoord.xy);
    const uint  z_src    = uint(clamp(v_depth_f32, 0.0, 4294967295.0));

    // ================= REGIÃO CRÍTICA POR PIXEL (ROV / INTERLOCK) =================
    beginInvocationInterlockARB();

    const uint raw_dst_col = imageLoad(u_ColorFB, px_coord).r;
    const uint raw_dst_z   = imageLoad(u_DepthZB, px_coord).r;
    const ivec4 Cd         = ivec4(unpack_u8x4(raw_dst_col));

    // Destination Alpha Test (DATE): testa bit 7 do Alpha de destino antes de Z-test!
    bool pass_all = true;
    if (date && (uint((Cd.a >> 7) & 1) != datm)) {
        pass_all = false;
    }

    if (pass_all && !eval_z_test(ztst, z_src, raw_dst_z)) {
        pass_all = false;
    }

    if (pass_all) {
        if (write_z) {
            imageStore(u_DepthZB, px_coord, uvec4(z_src, 0u, 0u, 0u));
        }

        if (write_rgb || write_a) {
            ivec3 out_rgb = Cs.rgb;
            // PABE: se ativo, só faz blend nos pixels onde o bit 7 do Alpha fonte == 1!
            const bool do_blend = abe && (!pabe || ((Cs.a & 0x80) != 0));
            if (do_blend) {
                const uint sel_a = st.alpha_reg & 3u;
                const uint sel_b = (st.alpha_reg >> 2) & 3u;
                const uint sel_c = (st.alpha_reg >> 4) & 3u;
                const uint sel_d = (st.alpha_reg >> 6) & 3u;
                const int  fix   = int((st.alpha_reg >> 8) & 0xFFu);

                ivec3 A = (sel_a == 0u) ? Cs.rgb : ((sel_a == 1u) ? Cd.rgb : ivec3(0));
                ivec3 B = (sel_b == 0u) ? Cs.rgb : ((sel_b == 1u) ? Cd.rgb : ivec3(0));
                int   C = (sel_c == 0u) ? Cs.a   : ((sel_c == 1u) ? Cd.a   : fix);
                ivec3 D = (sel_d == 0u) ? Cs.rgb : ((sel_d == 1u) ? Cd.rgb : ivec3(0));

                // Fórmula exata do GS: ((A - B) * C >> 7) + D
                ivec3 blended = (((A - B) * C) >> 7) + D;
                out_rgb = colclamp ? clamp(blended, ivec3(0), ivec3(255)) : (blended & ivec3(0xFF));
            }

            int out_a = Cs.a;
            if (fba) {
                out_a |= 0x80; // Alpha Correction: bitwise OR no MSB!
            }

            uvec4 candidate = uvec4(
                write_rgb ? uint(out_rgb.r) : uint(Cd.r),
                write_rgb ? uint(out_rgb.g) : uint(Cd.g),
                write_rgb ? uint(out_rgb.b) : uint(Cd.b),
                write_a   ? uint(out_a)     : uint(Cd.a)
            );

            // Aplica máscara bit-a-bit FRAME.FBMSK (1 = bit protegido, 0 = bit gravável)
            uint packed_new = pack_u8x4(candidate);
            uint final_col  = (raw_dst_col & st.fb_mask) | (packed_new & ~st.fb_mask);
            imageStore(u_ColorFB, px_coord, uvec4(final_col, 0u, 0u, 0u));
        }
    }

    endInvocationInterlockARB();
    // ==============================================================================
}
```

### 5.4 Seletor Automático Fast-Path vs Interlock-Path

Para não pagar o custo de `imageLoad`/`imageStore` nos draws 3D opacos comuns, o `VkGsRenderer` avalia este predicado booleano em C++ a cada mudança de registradores do GS:

```cpp
[[nodiscard]] constexpr bool requires_interlock_pipeline(const GsContextRegs& r) noexcept {
    if (r.date_enabled) return true;                                  // Destination Alpha Test
    if (r.pabe_enabled) return true;                                  // Per-pixel conditional blend
    if (r.fba_enabled)  return true;                                  // Bitwise OR 0x80 no alpha
    if (r.ate_enabled && r.afail != 0u) return true;                  // Descarte parcial (FB/ZB/RGB_ONLY)
    if ((r.fb_mask & 0xFFFFFFFFu) != 0u && (r.fb_mask & 0x0F0F0F0Fu) != 0u) {
        // FBMSK sub-canal (ex.: PSMCT24 preservando bits 24..31 ou bit-planes) exige read-modify-write!
        if (r.fb_mask != 0xFF000000u && r.fb_mask != 0x00FFFFFFu) return true;
    }
    if (r.abe_enabled) {
        if (!r.colclamp_enabled) return true;                         // Wrapping modular de 8 bits!
        // Se blending usa fatores que podem exceder UNORM dual-source ou lê Cd de forma não suportada
        if (r.alpha_a == r.alpha_d && r.alpha_c == 2u && r.alpha_fix > 0x80u) return true;
    }
    return false;
}
```

> **Sincronização na Transição Fast-Path ↔ Interlock-Path:** Compartilhe a mesma `VkImage` (`VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT`). Sempre que um *batch* alternar de *Fast-Path* (`vkCmdBeginRendering` com attachment normal) para *Interlock-Path* (`vkCmdBeginRendering` sem color attachment, gravando via `u_ColorFB` / `u_DepthZB`), feche o dynamic rendering pass e emita uma `VkImageMemoryBarrier2` (`COLOR_ATTACHMENT_OUTPUT` → `FRAGMENT_SHADER_READ | FRAGMENT_SHADER_WRITE`, layout `GENERAL`). Agrupe estados consecutivos para minimizar alternâncias.

## 6. Hooks Exclusivos de Static Recomp (`Semantic Tagging` e `HLE Post-FX`)

Diferente de um emulador, o código C++ recompilado do EE permite instrumentar funções do jogo usando `PS2_REGISTER_GAME_OVERRIDE`:

1. **Tagging Semântico Out-of-Band:** Exponha no runtime uma variável thread-local `ee_ctx.current_recomp_draw_tag` (`Default = 0`, `UI_2D = 1`, `World_3D = 2`, `Shadow_Volume = 3`, `Skip_Replaced_By_HLE = 4`). Ao entrar na função recompilada da câmera 3D do jogo, defina `World_3D`; ao entrar na rotina de HUD/Fontes, defina `UI_2D`. Essa tag viaja junto com a `DMAtag` até `GsPrimitiveState::recomp_tag`.
2. **Substituição HLE de *Channel Shuffle* (Post-FX em 1 Compute Dispatch):** Jogos como *God of War*, *Metal Gear Solid 2/3*, *Shadow of the Colossus* e *Silent Hill 2/3* executam centenas de `SPRITE`s `64x32` lendo `PSMT8H`/`PSMT4HL` sobre o próprio framebuffer ou Z-buffer para simular *Depth of Field*, *Bloom* e *Color LUT*. No seu Recomp:
   * Intercepte o endereço C++ da função de pós-processamento do jogo;
   * Leia diretamente da RAM do EE (`ee_ctx.rdram`) os parâmetros de alto nível da função (distância focal, intensidade do bloom, ponteiro da tabela RGB de 256 cores);
   * Envie um comando customizado `GifEvent::HlePostProcessShader` na fila do GIF e retorne imediatamente da função EE, pulando os 400 passes de `SPRITE` e rodando um único Compute Shader Vulkan nativo em 4K!

## 7. Roteiro Incremental de Implementação e Critérios de Aceite para o Neon

O agente deve executar a implementação estritamente nesta sequência de 5 marcos verificáveis, garantindo compilação limpa (`-Wall -Wextra -Werror -mavx2 -mfma`) e testes unitários passando antes de avançar ao próximo marco:

### Fase 1: Fundações Matemáticas SIMD, Arenas e Filas Lock-Free
* **Arquivos:** `simd_ps2_math.hpp`, `spsc_queue.hpp`, `dmac_walker.cpp`.
* **Testes Obrigatórios:**
  * Verificar que `vu_ftoi4` converte `2147483648.0f / 16.0f` para `0x7FFFFFFF` (e nunca `0x80000000`).
  * Verificar que `vu_div(1.0f, -0.0f)` retorna `-FLT_MAX` sem levantar `FE_DIVBYZERO` ou produzir `NaN`/`Inf`.
  * Teste multi-thread com 2 threads transferindo 10 milhões de pacotes na `SpscRingQueue` validando checksum CRC32 sem perda ou reordenação.

### Fase 2: Motor `VIF1 UNPACK` AVX2 e Double-Buffering (`TOP`/`TOPS`)
* **Arquivos:** `vif1_unpack.hpp`, `vif1_unpack_avx2.cpp`.
* **Testes Obrigatórios:**
  * Testar todos os 13 formatos (`S-32` até `V4-5`), cobrindo `USN = 0` e `USN = 1`, *Skipping Write* (`CL = 3, WL = 1`), *Filling Write* (`CL = 1, WL = 3`), `STMASK` com `WriteProtect` (`11b`), `MaskRow` (`01b`), `MaskCol` (`10b`) e `STMOD` (`1` e `2` delta accumulation).
  * Validar alternância `DBF` / `TOP` / `TOPS` em disparos consecutivos de `MSCAL`.

### Fase 3: Extrator `MPG`, Recompilador AOT da VU1 e Parser `XGKICK` com Sombra `float32`
* **Arquivos:** `mpg_extractor.py`, `vu1_cycle_sim.hpp`, `vu1_cpp_emitter.cpp`, `xgkick_parser.cpp`.
* **Testes Obrigatórios:**
  * Rodar `mpg_extractor.py` sobre um dump real de `VIF1` e validar que todos os *delay slots* de branches e `E-bit` estão incluídos no CFG.
  * Teste de regressão comparando a `vu_mem[1024]` final de um kernel AOT contra um interpretador VU1 ciclo-exato de referência: `vu_mem` inteira deve bater **bit-a-bit**, enquanto `shadow_f32` deve preservar os decimais sub-pixel perdidos pelo `FTOI4`.
  * Testar especificamente um loop com *software pipelining* de `DIV Q` sem `WAITQ` e um loop com hazard `IADDI vi01, vi01, -1` imediatamente seguido por `IBNE vi01, vi00`.

### Fase 4: `VramBlockTracker` de 4 MiB, Arbitrador GIF e Compute Shaders de Swizzle/Unswizzle
* **Arquivos:** `gif_arbitrator.cpp`, `vram_page_tracker.cpp`, `gs_swizzle_upload.comp`, `gs_unswizzle_clut.comp`.
* **Testes Obrigatórios:**
  * Reproduzir uma transferência `BITBLTBUF` + `TRXDIR (HOST->LOCAL)` de uma textura `PSMT8` + `CLUT` `PSMCT32` (`CSM1`), rodar `gs_unswizzle_clut.comp` em uma instância Vulkan *headless* e validar que os pixels `RGBA8` resultantes batem 100% com a tabela de swizzle de referência do GS (incluindo a inversão dos bancos `8..15` e `16..23` da `CLUT`).
  * Validar que `MSKPATH3` segura pacotes `PATH 3` na fronteira `EOP` enquanto `XGKICK` (`PATH 1`) escoa.

### Fase 5: Renderer Híbrido Vulkan 1.3 (Bindless + BDA + Fragment Shader Interlock)
* **Arquivos:** `vk_bindless_table.hpp`, `vk_gs_renderer.cpp`, `gs_uber.vert`, `gs_fast.frag`, `gs_interlock_rov.frag`.
* **Testes Obrigatórios:**
  * Renderizar um dump `.gs` (compatível com `PCSX2` / `parallel-gs-replayer`) com Validation Layers (`VK_LAYER_KHRONOS_validation`) e Synchronization Validation ativas com **zero erros ou warnings**.
  * Validar via captura RenderDoc que sequências de 100+ draws sem hazard RAW na VRAM são fundidas em um único `vkCmdDrawIndexedIndirect`, e que blending aditivo/subtrativo com `0x80 < alpha <= 0xFF`, `DATE` e `AFAIL = ZB_ONLY` produzem saída idêntica ao modelo de referência do GS.
