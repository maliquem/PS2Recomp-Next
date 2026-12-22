# PS2Recomp-Next — Estudo Arquitetural 10x e Roadmap de Autonomia Total

**Status:** Plano Oficial de Arquitetura e Execução (Fases 1–7)  
**Repositório Alvo:** `C:\src\PS2Recomp-Next` (`ps2_recomp_engine`)  
**Objetivo:** Tornar o `PS2Recomp-Next` um framework de recompilação estática de PlayStation 2 **100% autônomo** (zero dependência de código, headers ou ferramentas do `PS2Recomp` legado), superando o `PCSX2 Vulkan` em velocidade bruta, precisão visual/acústica e ergonomia de porte nativo para PC.

---

## 1. Diagnóstico do Estado Atual (Ponto de Partida)

### 1.1 O que o `PS2Recomp-Next` já possui hoje (100% independente de build)
- **Pipeline Lock-Free & EE Base (`include/common/`, `include/ee/`, `src/ee/`):** `SpscRingQueue` alinhada em 64 bytes, `FrameLinearArena` triple-buffered, matemática SIMD não-IEEE 754 (`simd_ps2_math.hpp` com saturação `FTOI0/4/12/15` e `vu_clamp_finite`), `xxhash64`, `EEContext` e `dmac_walker.cpp` (Source/Dest Chain, MFIFO e snapshot síncrono imediato dos 16 KiB de Scratchpad `0x70000000`).
- **VIF1 AVX2 & VU1 AOT (`include/vif_vu1/`, `src/vif_vu1/`, `tools/vu1_aot_compiler/`):** desempacotador `VIF1` vetorizado, parser `XGKICK` com fusão de *Shadow Float* pré-`FTOI4` + bit `ADC`, extrator `mpg_extractor.py`, lifter VLIW/CFG `vu1_cfg_lifter.hpp`, simulador de ciclos `vu1_cycle_sim.hpp` e gerador C++20 `vu1_cpp_emitter.cpp`.
- **GIF Arbitrator & GS Vulkan 1.3 (`include/gif/`, `include/gs_vk/`, `src/gs_vk/`):** arbitragem `PATH 1/2/3` (`MSKPATH3`), tags semânticas (`semantic_tags.hpp`), VRAM canônica de 4 MiB rastreada em 512 páginas (8 KiB) e 16.384 blocos (256 B), tabela bindless (`VK_EXT_descriptor_indexing`) e 9 shaders SPIR-V Vulkan 1.3 (incluindo `gs_interlock_rov.frag`).
- **IOP Stub & CTest (`src/iop_hle/`, `tests/`):** `IopAsyncService` com filas SPSC e mixer PCM básico + 5 suítes de testes zero-dependência.

### 1.2 Por que ainda dependemos do `PS2Recomp` legado para rodar jogos completos (ex.: Busin 1 e Busin 0)
Hoje o `PS2Recomp-Next` opera acoplado ao `PS2Recomp` via `PS2X_HAS_RECOMP_ENGINE=1` apenas em 3 pontos (`gs_vk_rov_backend.cpp`, `ps2_vu1_core.cpp` e `ps2_vif1_interpreter.cpp`). Ainda faltam no `Next`:
1. **Analisador de ELF e Recompilador Estático da CPU principal (`R5900` → C++20).**
2. **Alocador de Memória FastMem e Kernel do Emotion Engine** (threads do jogo, semáforos, event flags, timers, interrupções VBlank/DMAC e syscalls Sony).
3. **Subsistema IOP Real e SPU2 Completo** (`iop_async_service.cpp` atual responde valores fixos `1`/`0` sem ler disco/ISO, sem Memory Card, sem executar `.IRX` de som e sem ADPCM/ADSR/Reverb).
4. **Camada Host de PC & Pipeline HD** (janela SDL3, swapchain Vulkan na tela, VRR/frame pacing, áudio low-latency, FMV, pacotes de texturas HD 4x/8x, HDR10/scRGB, Smooth Motion e `--qa-dump`).
5. **SDK Reutilizável de Porte PC (`ps2_port_sdk`)** desacoplando o menu nativo de 6 abas, input de mouse/teclado em 1ª/3ª pessoa, ícones dinâmicos e ponte L10N hoje presos em `Busin Project Recomp/src/common`.

---

## 2. Arquitetura-Alvo do `PS2Recomp-Next` Autônomo

```mermaid
flowchart LR
    ELF["ELF / IRX / CHD do Jogo"] --> LIFTER["ps2_next_recomp (CFG Nativo + IR SSA C++20)"]
    LIFTER --> EE["Thread 1: EE Core + FastMem 4 GiB + Micro-Fibras"]
    SDK["ps2_port_sdk (Hooks, Menu GS 6 Abas, Input PC, L10N)"] --> EE
    EE -->|"Snapshot SPRAM + SPSC Batch"| VIF["Thread 2: VIF1 AVX2 + Workers VU1 AOT/JIT"]
    EE -->|"SIF RPC / DMA Lock-Free"| IOP["Thread 3: IOP Fast-HLE + R3000A IRX JIT + SPU2 AVX2"]
    HOST["Host SDL3 + VFS (.ISO/.CHD/Overlay) + WASAPI"] --> IOP
    VIF -->|"XGKICK + Shadow f32 + PATH 1/2"| GS["Thread 4: GS Vulkan 1.3 (90% HW ROP + 10% ROV)"]
    EE -->|"PATH 3"| GS
    GS -->|"Frame Graph: HD BC7 + Widescreen + HDR + Smooth Motion"| PRES["Swapchain VRR + --qa-dump (agy-vision / PerfHelper)"]
```

---

## 3. Estudo Profundo: Os 7 Pilares do Salto 10x

### Pilar 1 — Analisador ELF Nativo Sem Ghidra & Lifter R5900 em SSA (`tools/ps2_next_recomp`)
* **Gargalos medidos no `PS2Recomp` legado:**
  * Exige projeto manual no Ghidra (`ExportPS2Functions.java`) para jogos comerciais *stripped* (`SLPM_620.98`, `SLPM_653.78`), pois o `ps2xAnalyzer` nativo é apenas um scanner simples de `JAL`.
  * Emissão baseada em macros pesadas (`ps2_runtime_macros.h`, 44 KB) que leem e gravam `__m128i r[32]` na struct `R5900Context` a cada instrução, inflando os `.cpp` gerados.
  * `register_functions.cpp` precisa ser compilado com `/Od /GL-` para não estourar tempo/RAM do compilador, e saltos indiretos (`JR`/`JALR`) consultam hash map em tempo de execução.
* **Solução 10x no `PS2Recomp-Next`:**
  1. **Recuperador Nativo de CFG & Jump Tables (Zero Ghidra obrigatório):** varredura recursiva multi-passe com *value-set analysis* para tabelas de salto (`sltiu` + `sll` + `daddu/addu` + `lw` + `jr`), detecção de *tail-calls*, prólogos/epílogos de pilha e banco binário mmap de assinaturas *fuzzy* do SDK Sony (versões 1.x a 3.x JP/US/EU). Importação de CSV do Ghidra permanece apenas como override opcional.
  2. **IR SSA Leve com Promoção Escalares 64-bit vs MMI 128-bit:** ~95% das instruções do R5900 operam apenas nos 64 bits baixos. O emissor mantém registradores escalares em variáveis locais `uint64_t` mapeadas direto nos registradores físicos x86-64 (`rax..r15`), promovendo para `__m128i` somente em blocos que executam instruções MMI 128-bit (`PADDW`, `PEXTLW`, `LQ`, `SQ`) ou em fronteiras de chamada.
  3. **Tabela Plana Direta `O(1)` para `JR` / `JALR`:** como os 32 MiB de RDRAM possuem no máximo `8.388.608` instruções alinhadas a 4 bytes, uma tabela estática de 2 níveis (páginas de 64 KiB em `.rdata`, sem `register_functions.cpp` dinâmico) transforma qualquer salto indireto em **1 acesso indexado direto**, compilando em `< 0,5 s` com LTO completo (`/GL /LTCG` ou `-flto=thin`).
  4. **VU0 Macro (`COP2`) e VU0 Micro Unificados:** reutiliza o `vu1_cfg_lifter` e `simd_ps2_math.hpp` para emitir AVX2/SSE4.1 inline no modo Macro e AOT/JIT no modo Micro, eliminando 100% do interpretador lento de `VU0`.

### Pilar 2 — Arena Virtual FastMem de 4 GiB via MMU do SO (`ps2::ee::FastMemArena`)
* **Gargalo medido no `PS2Recomp` legado:** cada `LW`, `SW`, `LD`, `SD`, `LQ`, `SQ` executa comparações em software para distinguir RDRAM (`0x00000000`), espelhos KSEG0/KSEG1 (`0x80000000`, `0xA0000000`), espelhos uncached (`0x20000000`, `0x30000000`), Scratchpad (`0x70000000`) e registradores MMIO (`0x10000000`, `0x12000000`).
* **Solução 10x no `PS2Recomp-Next`:**
  * Reserva um espaço virtual contíguo de **4 GiB** (`VirtualAlloc2` + `MapViewOfFile3` no Windows 11; `memfd_create` + `mmap` no Linux):
    * Os mesmos 32 MiB físicos de RDRAM são espelhados por hardware nos offsets `0x00000000`, `0x20000000`, `0x30000000`, `0x80000000` e `0xA0000000`;
    * Os 16 KiB de Scratchpad são mapeados diretamente em `0x70000000` (e alias `0xF0000000`).
  * **Resultado no código C++ gerado:** todo load/store de memória vira uma única instrução nativa x86-64 (`*reinterpret_cast<T*>(fastmem_base + guest_addr)`), com **zero branches e zero máscaras**.
  * **MMIO Estático + Guard Pages:** acessos MMIO com base constante (`LUI 0x1000` / `LUI 0x1200`, >99% dos acessos em jogos comerciais) são detectados em compile-time pelo lifter e convertidos em chamadas diretas (`dmac_write<0x10009000>()`). O `< 1%` dinâmico cai em *guard pages* tratadas por handler VEH/SIGSEGV com cache rápido.

### Pilar 3 — Kernel EE Determinístico sobre Micro-Fibras Cooperativas (`ps2::ee::Kernel`)
* **Gargalo medido no `PS2Recomp` legado (Estudo 03):** o `EeScheduler.cpp` dependia de `_setjmpex`/`longjmp` e exceções C++ (`_NLG_Return2` consumindo sozinho `0,89 ms/f` no Busin 0) e chamava `accountCycles` em excesso.
* **Solução 10x no `PS2Recomp-Next`:**
  * **Micro-Fibras Stackful x86-64 (`~15 ns` por switch):** cada `GuestThread` ativa do PS2 (limite Sony de 256 threads) possui uma pilha host dedicada leve e troca de contexto salvando apenas os registradores *callee-saved* da ABI Win64/SysV (~20 instruções, zero chamada ao kernel do Windows e zero SEH unwind).
  * **Contagem Estática de Ciclos por Superbloco:** o lifter calcula em compile-time o peso exato de ciclos do bloco básico e debita `ctx.cycle_budget` apenas nos *back-edges* de laços e chamadas, disparando `Timers 0–3`, `VBlank` e fatias de escalonamento com custo próximo de zero.
  * **Determinismo Total & SaveStates `zstd` (`< 5 ms`):** como os pontos de *yield* ocorrem exclusivamente em syscalls ou estouro determinístico de `cycle_budget`, o estado completo do jogo é 100% reproduzível e serializável em blocos versionados independentes do layout binário do `.exe`.

### Pilar 4 — IOP Híbrido de 3 Camadas + SPU2 48 Vozes AVX2 (`ps2::iop`)
* **Gargalos medidos:** no `PS2Recomp-Next` atual, `iop_async_service.cpp` é apenas um stub; no `PS2Recomp` legado, o `ps2xIOP` interpreta R3000A na `GameThread` (`0,54–1,19 ms/f`) e o `Spu2Synth` escalar custa `0,70–0,81 ms/f`.
* **Solução 10x no `PS2Recomp-Next` (100% assíncrona na Thread 3):**
  1. **Fast-HLE Nativo Zero-Copy para I/O Padrão:**
     * `CDVDMAN/CDVDFSV` com leitura direta de `.ISO` (2048 B), `.BIN/.CUE` (CD Mode 1/Mode 2 2352 B), **`.CHD` comprimido** (sem exigir extração prévia do disco!) e **Mod/L10N Overlay VFS** em memória;
     * `MCMAN/MCSERV` compatível com Memory Cards `.ps2` (formato PCSX2) e diretórios virtuais compartilháveis entre franquias (ex.: importação de save `Busin 1 → Busin 0`);
     * `PADMAN` / `SIO2MAN` com polling lock-free de baixíssima latência.
  2. **Mini-JIT / AOT R3000A para `.IRX` Proprietários:** jogos comerciais carregam drivers `.IRX` customizados de áudio e streaming (`MUS.IRX`, `ASDMUS.IRX`, `MODHSYN`, `MODMIDI`, `CRI ADX`, `TSNDDRV`). Um compilador leve de blocos básicos MIPS I (32 bits) executa qualquer `.IRX` real sem BIOS da Sony e `15x–20x` mais rápido que o interpretador do `ps2xIOP`.
  3. **SPU2 Completo Vetorizado em `SoA` (AVX2):** decodificação ADPCM PS2 em SIMD, envelope ADSR exato em hardware, Pitch Modulation, Noise, 2 Cores (24 + 24 vozes), **Reverb IIR hardware PS2 vetorizado**, *early-skip* de vozes silenciosas e tap Float32 `48 kHz` pré-limiter integrado para auditoria no `agy-vision`. Meta: `< 0,08 ms/f`.

### Pilar 5 — GS Vulkan 1.3 "Uncorked" & Pipeline HD Semântico (`ps2::gs_vk`)
* **Base já conquistada e sincronizada em `2d65e6a` (paridade 100% com `Busin/ps2_recomp_engine@08d1caa`, Etapas 5.1–8.4):**
  * Fast-Path Hardware ROP com Dual-Source Blending, `D32<->R32` Early-Z e suporte a `AFAIL=FB_ONLY/RGB_ONLY` em HW ROP + rastreamento de alpha por bloco (`78d8c5a`, `bcd2e22`, `9a0da0d`);
  * Command Tape com pre-batching compute, versionamento de CLUT/texturas, *lossless tile pruning* e *lazy `resolve_texture` pages* (`374d7c2`, `2f87b9a`, `2d65e6a`);
  * Self-RTT exato de 1 bit + batching de blur em tiles (`3a89b17`), `download_vram_raw` / `VramCopyLinear` (`c7f8541`) e publicação SPSC em lote com `consumer_sleeping` (`60693c6`).
* **Próximo salto 10x no `PS2Recomp-Next` autônomo (zero dependência de `PS2Recomp/gs_hd_texture_*`):**
  1. **`VK_KHR_dynamic_rendering` Puro & Pipeline Library Zero-Stutter:** eliminar objetos legados `VkRenderPass`/`VkFramebuffer` fixos e pré-aquecer permutações de shaders em cache persistente em disco.
  2. **HD Texture Manager Nativo no Core (`include/gs_vk/hd_tex_manager.hpp`):** substituição zero-copy por hash `xxh3-64` (`BC7` / `RGBA8` com mipmaps e streaming assíncrono lock-free plugado direto na `VkBindlessTable`), eliminando qualquer dependência do `gs_hd_texture_manager.cpp` do `PS2Recomp`.
  3. **Widescreen/Ultrawide 3D Semântico & HDR/Smooth Motion no Frame Graph:** separação automática `UI_2D` ancorada vs `WORLD_3D` expandido usando *Shadow Float* pré-`FTOI4`, saída HDR10/scRGB linear e Smooth Motion 120/240 Hz protegendo a camada de UI.

### Pilar 6 — `ps2_port_sdk`: Transformando o Framework do Busin em SDK Universal
* **Objetivo:** Desacoplar tudo o que foi construído em `Busin Project Recomp/src/common` do `PS2Runtime` antigo e entregá-lo pronto em `PS2Recomp-Next/include/sdk/`:
  * **`HookRegistry` & `GuestPtr<T>`:** interceptação limpa em C++20 antes, depois ou em substituição a qualquer função MIPS sobre a arena `FastMem`.
  * **`NativeMenuKit` (Zero RmlUi):** o menu completo de 6 abas (`DISPLAY`, `GRAPHICS`, `AUDIO`, `CONTROLS`, `BINDS`, `SYSTEM`) renderizado através dos próprios primitivos GS 2D do jogo-alvo, bastando registrar uma struct `NativeOptionsBackend` (~80 linhas de callbacks de retângulo, texto e som).
  * **`PcInputKit` & `PromptIcons`:** remapeamento completo teclado/mouse/gamepad, controlador de câmera 1ª/3ª pessoa em float, cursor HD customizável e troca automática de ícones DualSense / Xbox / Teclado+Mouse.
  * **`L10nOverlayKit`:** integração direta com arquivos `.jsonl` do `GameTranslation` e tabelas de largura variável (VWF) / atlas de fontes 4x HD.

### Pilar 7 — Telemetria e QA Autônomo Fechado (`agy-vision` + `PerformanceHelper`)
* Todo executável gerado pelo `PS2Recomp-Next` já inclui de fábrica:
  * `--qa-dump <dir>`: captura determinística dos passes do Frame Graph (`final`, `scene_raw`, `native_1x`, `depth`, `ui_plane`), tap de áudio SPU2 Float32 `48 kHz` e manifesto JSON de telemetria (`rp_per_frame`, `barriers_per_frame`, `hw_rop_ratio`, `vu1_aot_hit_rate`) pronto para auditoria `VIS_*` e `AUD_*` no **`agy-vision`**.
  * `--bench-vblanks <N> --headless`: modo de benchmark determinístico sem limite de VSync para comparação estatística A/B pareada (Wilcoxon / Hodges-Lehmann) no **`PerformanceHelper`**.

---

## 4. Roadmap de Implementação em 7 Fases

> **Nota de Baseline Verificada (`2d65e6a`):** As Etapas 5.1 a 8.4 do GS Vulkan Uncork (HW ROP Dual-Source, Command Tape Compute Pre-Batching, `AFAIL` 2-pass coalescing, Lossless Tile Pruning, Lazy Texture Pages e SPSC Batch Publish) **já estão 100% integradas e sincronizadas** com `Busin Project Recomp/ps2_recomp_engine@08d1caa` (zero diferenças de código).

| Fase | Nome | Entregáveis Principais em `PS2Recomp-Next` | Gate de Verificação | Executor Pareto |
| :--- | :--- | :--- | :--- | :--- |
| **Fase 1** *(Concluída)* | **GS Vulkan 1.3 Pipeline Cache & HD Texture Core** | `VkPipelineCache` persistente validado por UUID/XXH3-64 + pre-warm `FastRopKey`, samplers mipmapped/aniso 8x (`4..7`) e `HdTexManager` zero-dependência (`ps2t-v1-xxh3-64` AVX2, `PNG`/`DEFLATE` e `DDS BC7` GPU+CPU com streaming SPSC lock-free). | **6/6 suítes CTest verdes (`1,62s`, `0` warnings `-Werror`, `0` erros Vulkan)**. | `neon-xhigh` |
| **Fase 2** *(Concluída)* | **FastMem 4 GiB & Kernel EE de Micro-Fibras** | `FastMemArena` 4 GiB (`VirtualAlloc2` + `MapViewOfFile3`, 10 views + VEH MMIO x86-64/VEX), `MicroFiber` x86-64 (`~11–12,5 ns/switch`), `FlatFnTable` `O(1)` 2 níveis, `EeKernel` Sony completo (`Threads`, `Semas`, `EventFlags`, `Timers`, `INTC`/`DMAC`, `Alarms` auto-reagendáveis, `VBlank`, Syscalls) e SaveStates `PS2S` (`LZ4` AVX2 + `XXH3-64`, `33,6 MB -> 130 KB` em `6,7 ms`). | **8/8 suítes CTest verdes (`2,06s`, `0` warnings `-Werror`, replay determinístico bit-exato)**. | `neon-xhigh` + `neon-high` |
| **Fase 3** | **IOP Híbrido Real + SPU2 AVX2 Completo** | Loader `.IRX`/`IOPRP`, Mini-JIT R3000A, Fast-HLE (`CDVD` `.ISO/.BIN/.CHD` + Overlay VFS, `MCMAN`, `PADMAN`) e SPU2 48 vozes SoA AVX2 (ADPCM, ADSR, Reverb IIR, tap 48 kHz). | `ps2_iop_irx_jit_tests` + `ps2_spu2_avx2_tests` (`< 0,15 ms/f` combinados, paridade acústica). | `neon-high` / `neon-xhigh` |
| **Fase 4** | **Analisador ELF Sem Ghidra & Lifter R5900/VU0 SSA** | `tools/ps2_next_recomp`: parser ELF, CFG + jump tables nativo, banco de símbolos SDK Sony, IR SSA 64-bit/MMI, VU0 Macro/Micro AVX2, MMIO estático e fallback micro-JIT VU1. | Recompilar `SLPM_620.98` e `SLPM_653.78` *stripped* em `< 2 s` sem Ghidra, compilando limpo com LTO. | `helium-xhigh` + `hydrogen-high` |
| **Fase 5** | **Host PC Moderno, Pipeline HD/HDR & `--qa-dump`** | Janela SDL3 + Swapchain Vulkan 1.3 VRR, áudio WASAPI/SDL3 low-latency, FMV `MPEG2/PSS`, HD Texture Pack `BC7`/`xxh3-64`, Widescreen Semântico, HDR10/scRGB, Smooth Motion e `--qa-dump`. | App standalone abrindo janela/áudio e passando 100% em `agy-vision` (`VIS_*` e `AUD_*`). | `neon-xhigh` + `hydrogen-high` |
| **Fase 6** | **`ps2_port_sdk` Universal** | `HookRegistry`, `NativeMenuKit` (6 abas GS sem RmlUi), `PcInputKit`, `PromptIcons`, `CursorKit` e `L10nOverlayKit` (`.jsonl` `GameTranslation` + VWF HD) em `include/sdk/`. | Exemplo/teste plugando menu de 6 abas e mouse PC em `<= 80` linhas de callbacks. | `hydrogen-high` |
| **Fase 7** | **Migração Completa do `Busin Project Recomp`** | Remoção total do submódulo legado `PS2Recomp` em `Busin Project Recomp`, rodando Busin 1 e Busin 0 100% sobre o `PS2Recomp-Next` autônomo. | Paridade visual/áudio total no `agy-vision` + `< 3,0 ms/f` (Busin 1 6x) e `< 5,0 ms/f` (Busin 0 B1F/Town 6x) no `PerformanceHelper`. | `neon-high` + `helium-medium` |

---

## 5. Estrutura de Diretórios Alvo Completa do `PS2Recomp-Next`

```text
PS2Recomp-Next/
├── CMakeLists.txt
├── docs/
│   └── ROADMAP_AUTONOMO_10X.md
├── include/
│   ├── common/          # SpscRingQueue, FrameLinearArena, simd_ps2_math, xxhash64
│   ├── ee/              # EEContext, FastMemArena (4 GiB), FiberScheduler, EeKernel, FlatFnTable, SaveState
│   ├── vif_vu1/         # VIF1 AVX2, VU0/VU1 Context + Shadow Float, VU1 AOT Registry + Fallback Micro-JIT
│   ├── gif/             # GIF Arbitrator (PATH 1/2/3) + Semantic Tags (UI_2D, WORLD_3D, SHADOW, FMV)
│   ├── iop_hle/         # IopSubsystem, IrxLoader, R3000aMiniJit, CdvdChdVfs, McServ, PadMan, Spu2Avx2
│   ├── gs_vk/           # GsState, VramBlockTracker, VkBindlessTable, VkGsRenderer (ROP + ROV), HdTexManager
│   ├── host/            # Sdl3VkHost, FrameGraph (HDR10/scRGB, SmoothMotion), AudioSink, QaDump, BenchHarness
│   └── sdk/             # HookRegistry, GuestPtr, NativeMenuKit (6 abas), PcInputKit, PromptIcons, L10nOverlayKit
├── src/
│   ├── ee/
│   ├── vif_vu1/
│   ├── gif/
│   ├── iop_hle/
│   ├── gs_vk/
│   │   └── shaders/     # SPIR-V Vulkan 1.3 (Fast ROP Dual-Source, Early-Z, ROV Interlock, Compute Upload/CLUT, PostFX)
│   ├── host/
│   └── sdk/
├── tools/
│   ├── vu1_aot_compiler/
│   └── ps2_next_recomp/ # Analisador ELF/CFG sem Ghidra + Banco SDK Sony + Emissor C++20 SSA
└── tests/               # Suítes unitárias, benchmarks headless e testes de integração Vulkan/IOP/Kernel
```

---

## 6. Metas Quantitativas Inegociáveis ("Definition of Done")

1. **Zero Dependência Legada:** nenhum header, biblioteca ou ferramenta do `PS2Recomp` antigo presente na árvore de build.
2. **Velocidade de Build e Iteração:** análise + emissão C++20 de um ELF comercial de ~10.000 funções em `< 2,0 s` sem Ghidra; linkagem final com LTO sem unidades `/Od` gigantes.
3. **Eficiência de GPU (Escala 6x / 4K):** `>= 85%` dos pixels resolvidos via Hardware ROP nativo, `<= 10` RenderPasses por quadro e `<= 20` barreiras `Graphics <-> Compute` por quadro.
4. **Eficiência de CPU Multi-Core:** `0` branches em loads/stores de RAM e Scratchpad, `< 20 ns` por switch de thread EE, `< 0,15 ms/f` de custo combinado IOP+SPU2 fora da thread EE e **quadro total mais rápido que o `PCSX2 Vulkan` na mesma máquina** (`< 3,0 ms/f` em Busin 1 6x e `< 5,0 ms/f` em Busin 0 Town/B1F 6x).
