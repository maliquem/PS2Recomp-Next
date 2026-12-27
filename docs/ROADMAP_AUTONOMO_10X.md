# PS2Recomp-Next — Estudo Arquitetural 10x e Roadmap de Autonomia Total

**Status:** Fases 1–11 Concluídas (`19/19` suítes CTest verdes) — Arquitetura Oficial & Portfólio Comercial Validado  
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

## 4. Roadmap de Implementação em 11 Fases

> **Nota de Baseline Verificada (`2d65e6a`):** As Etapas 5.1 a 8.4 do GS Vulkan Uncork (HW ROP Dual-Source, Command Tape Compute Pre-Batching, `AFAIL` 2-pass coalescing, Lossless Tile Pruning, Lazy Texture Pages e SPSC Batch Publish) **já estão 100% integradas e sincronizadas** com `Busin Project Recomp/ps2_recomp_engine@08d1caa` (zero diferenças de código).

| Fase | Nome | Entregáveis Principais em `PS2Recomp-Next` | Gate de Verificação | Executor Pareto |
| :--- | :--- | :--- | :--- | :--- |
| **Fase 1** *(Concluída)* | **GS Vulkan 1.3 Pipeline Cache & HD Texture Core** | `VkPipelineCache` persistente validado por UUID/XXH3-64 + pre-warm `FastRopKey`, samplers mipmapped/aniso 8x (`4..7`) e `HdTexManager` zero-dependência (`ps2t-v1-xxh3-64` AVX2, `PNG`/`DEFLATE` e `DDS BC7` GPU+CPU com streaming SPSC lock-free). | **6/6 suítes CTest verdes (`1,62s`, `0` warnings `-Werror`, `0` erros Vulkan)**. | `neon-xhigh` |
| **Fase 2** *(Concluída)* | **FastMem 4 GiB & Kernel EE de Micro-Fibras** | `FastMemArena` 4 GiB (`VirtualAlloc2` + `MapViewOfFile3`, 10 views + VEH MMIO x86-64/VEX), `MicroFiber` x86-64 (`~11–12,5 ns/switch`), `FlatFnTable` `O(1)` 2 níveis, `EeKernel` Sony completo (`Threads`, `Semas`, `EventFlags`, `Timers`, `INTC`/`DMAC`, `Alarms` auto-reagendáveis, `VBlank`, Syscalls) e SaveStates `PS2S` (`LZ4` AVX2 + `XXH3-64`, `33,6 MB -> 130 KB` em `6,7 ms`). | **8/8 suítes CTest verdes (`2,06s`, `0` warnings `-Werror`, replay determinístico bit-exato)**. | `neon-xhigh` + `neon-high` |
| **Fase 3** *(Concluída)* | **IOP Híbrido Real + SPU2 AVX2 Completo** | `deflate_codec` (RFC 1951/1950), `IopCore` (20 libs Sony HLE `O(1)`), `IrxLoader`/`IOPRP`, `R3000aMiniJit` x86-64 (cache de 6 GPRs + SMC `O(1)`), `CdvdVfs` (`.ISO`/`.BIN`/`.CHD` v5 + Overlay VFS), `McServHle` (ECC Hamming `528 B` + Folder Card), `PadManHle` (seq-lock DMA `32 B`), `Spu2Avx2` (48 vozes SoA AVX2, PS-ADPCM, ADSR/PMON/Noise, Reverb IIR + tap Float32 `48 kHz`), `IopSubsystem` e `PS2S` v1.1 (`IOPM`+`SPU2`). | **10/10 suítes CTest verdes (`3,65s`, `0` warnings `-Werror`, Mini-JIT `35,46x`, SPU2 48v+Reverb `0,137 ms/f`, Thread 3 combinada `0,087 ms/f`)**. | `neon-high` / `neon-xhigh` |
| **Fase 4** *(Concluída)* | **Analisador ELF Sem Ghidra & Lifter R5900/VU0 SSA** | `R5900Decoder` + `R5900RefInterpreter` (MIPS III/R5900, MMI 128-bit, COP1 não-IEEE 754, VU0 Macro), `ElfAnalyzer` sem Ghidra (4 passadas: CFG + VSA jump tables + banco SDK/Syscall Sony), `r5900_runtime_ops`, `SsaLifterEmitter` (promoção escalar 64-bit, dobramento estático MMIO `0` VEH, sharding C++20 + `FlatFnTable`), CLI `ps2_next_recomp` e `Vu1MicroJit` dinâmico com invalidação SMC. | **12/12 suítes CTest verdes (`19,71s`, `0` warnings `-Werror`, paridade bit-exata via DLL `clang++ -shared -Werror`, `0` traps VEH MMIO, `SLPM_620.98`: `14.438` funcs / `976` jump tables em `0,63s`, `SLPM_653.78`: `16.981` funcs / `1.726` jump tables em `0,98s`, `< 2,0s` cada)**. | `neon-high` / `neon-xhigh` |
| **Fase 5** *(Concluída)* | **Host PC Moderno, Pipeline HD/HDR & `--qa-dump`** | `AudioSink` (SPSC `48 kHz` Float32, soft-knee limiter, SDL3/WASAPI/Null), `PssDemuxer` + `Mpeg2IpuDecoder` AVX2, `QaDumper` (`RQABUF01` + BLAKE3 + WAV) & `BenchHarness`, `VkFrameGraph` (3 compute shaders SPIR-V: Smooth Motion ME+Warp, HDR10 ST.2084 PQ / scRGB, UI `4:3` semântico), `VkWindowHost`/`VkSwapchainPresenter` (Win32 `--hidden-window` sem roubo de foco + SDL3 dinâmico + VRR/HDR) e executável `ps2_next_host`. | **14/14 suítes CTest verdes (`0` warnings `-Werror`, `0` erros Vulkan Validation, `agy-vision check-dump` 100% `passed: true` em SDR `4:3` 2x, HDR `scRGB`+Smooth Motion `16:9` 2x e `HDR10`+`.PSS` FMV)**. | `neon-xhigh` + `hydrogen-high` |
| **Fase 6** *(Concluída)* | **`ps2_port_sdk` Universal** | `HookRegistry` + `GuestPtr<T>` + `MipsAbi`, `PcInputKit` (64 ações + câmera 1ª/3ª + `PadManHle`), `PromptIconsKit` (`512x128` RGBA8 + histerese), `CursorKit` (`128x32` RGBA8 + auto-hide), `L10nOverlayKit` (`.jsonl` `XXH3-64` + VWF 4x HD PT-BR) e `NativeMenuKit` (6 abas GS sem RmlUi + `.ini`) em `include/sdk/`. | **15/15 suítes CTest verdes (`0` warnings `-Werror`, plugin 6 abas + mouse em `<= 80` linhas via `static_assert`, 0 erros Vulkan Validation)**. | `hydrogen-high` |
| **Fase 7** *(Concluída)* | **Migração Completa do `Busin Project Recomp`** | Remoção total do submódulo legado `PS2Recomp` em `Busin Project Recomp`, rodando Busin 1 e Busin 0 100% sobre o `PS2Recomp-Next` autônomo (`Ps2VmRuntime`, `MpegHleBridge` sem FFmpeg, `PortSdkSuite` sem ImGui/RmlUi, duplo-buffer `DISPFB` e isolamento `UI_2D` em `kUiVirtualFbp = 0x8000u`). | **16/16 suítes CTest verdes em `PS2Recomp-Next`**, **2/2 suítes CTest + `test_extract_disc.py` verdes em `Busin Project Recomp`**, QA visual 6x `agy-vision` e multimodal verificado em cenas comerciais, e frametimes P50 em 6x (4K) / 300 VBlanks de **`2,38 ms/frame` (87,9% HW ROP)** no Busin 1 e **`2,28 ms/frame` (98,0% HW ROP)** no Busin 0. | `neon-high` + `helium-medium` |
| **Fase 8** *(Concluída)* | **Pipeline Universal Next-Gen Post-FX & Otimização 10x** | Exportação hardware `VK_FORMAT_D32_SFLOAT` (`prepare_present_frame_ex` com latch automático Normal-Z / Reversed-Z e zero passe extra de geometria), `include/host/postfx_profile.hpp` (`Off`, `AuthenticPlus`, `DungeonAtmospheric`, `OutdoorCinematic`, `UltraNextGen`, `Custom`), 5 compute shaders SPIR-V Vulkan 1.3 (`gs_postfx_gtao_ssgi.comp`, `gs_postfx_fog_pcss.comp`, `gs_postfx_bloom_down.comp`, `gs_postfx_bloom_up.comp`, `gs_postfx_dlaa_compose.comp`), linhas roláveis Graphics no `NativeMenuKit` + persistência `[PostFX]` em `.ini` e gating lazy `output_flags` (~85% menos banda de escrita em storage images em 4K). | **17/17 suítes CTest verdes (`23,83s`, `0` warnings `-Werror`, `0` erros Vulkan Validation)**; QA comercial 6x (`4096x2688`, `16:9`, `scRGB`) `agy-vision` `passed: true` (`failed_rules: []`, zero bleed de UI) em Busin 1 e Busin 0; frametimes 300 VBlanks em 6x 4K de **`~3,06 ms/frame` P50 (`2,48 ms` min)** em Busin 1 e **`3,51–3,82 ms/frame` P50 (`100%` HW ROP)** em Busin 0. | `neon-xhigh` + `neon-high` |
| **Fase 9** *(Concluída)* | **Performance 120–240 Hz VRR, Visual SOTA PBR/SSR, Áudio Hi-Fi & BC7 Baker (9A + 9B)** | **Fase 9A:** Smooth Motion sub-frame `120–240 Hz` VRR (`step_interpolated_subframe`), `SplitRateCameraInterpolator` (menor arco `[-π, π]`, cut-snap e ângulos Sony 12/16-bit), contador `O(1)` `micro_mem_generation` + cache JIT VU1 de 32 slots, promoção Dual-Source Fast-ROP para fades 2D (`RevAlpha`/`DstAttenuate`/`SrcModulate`) + promoção `PSMZ32` com Z desabilitado, worker assíncrono `VkFrameGraph` e CTest #18 (`ps2_phase9a_perf_splitrate_tests`). **Fase 9B:** `Vu1SceneProbe`, half-res Rough SSR (`gs_postfx_ssr.comp`) + GPU Auto-Exposure HDR zero-stall pré-`UI_2D` (`gs_postfx_auto_exposure.comp`), `HdTexManager` v2 com companheiros PBR `_n`/`_orm` + encoder PNG + baker DDS BC7 Mode-6 mipmapped + `--dump-textures`/`--bake-hd-pack`, `Spu2Avx2` `HiFiPolyphaseSinc` + crossfeed binaural de fone e deblocking adaptativo 8×8 MPEG-2 `.PSS` + CTest #19 (`ps2_phase9b_visual_audio_bc7_tests`). | **19/19 suítes CTest verdes (`0` warnings `-Werror`, `0` erros Vulkan Validation)**; `av_verify_visual` `PASS` em `ps2_next_host --postfx ultra --smooth-motion on`; revisão limpa `/analise` concluída. | `neon-xhigh` + `neon-high` |
| **Fase 10** *(Concluída)* | **`Busin Project Recomp` — Adoção Completa & Polimento de Produção** | Consolidação final do `Busin Project Recomp` (*Wizardry: Tale of the Forsaken Land* `SLPM_620.98` e *Busin 0: Wizardry Alternative Neo* `SLPM_653.78` v2.01) 100% sobre o núcleo `PS2Recomp-Next` (Fases 1–9), integrando Smooth Motion `120–240 Hz`, `SplitRateCameraInterpolator`, Post-FX Next-Gen (GTAO/SSGI/PCSS/Volumetric Fog/SSR/Auto-Exposure/Bloom/DLAA), áudio Hi-Fi Sinc + crossfeed binaural, pacotes 4x HD BC7 e menu nativo de 6 abas em produção. | Suítes de teste e QA visual `agy-vision` 100% verdes em Busin 1 e Busin 0 em escala 6x (4K) + `16:9` + `scRGB`, zero dependência legada (`PS2Recomp`/`ImGui`/`RmlUi`/`FFmpeg`). | `neon-high` + `hydrogen-high` |
| **Fase 11** *(Concluída)* | **Expansão do Portfólio PS2 (*Hungry Ghosts*, *Kowloon Youma Gakuenki re:charge*, *Fuuun Bakumatsuden*) & Endurecimento Upstream** | Validação multi-estúdio e multi-compilador em três títulos comerciais adicionais de arquiteturas distintas — **Hungry Ghosts (`SCPS-15046`, Metrowerks CodeWarrior)**, **Kowloon Youma Gakuenki re:charge** e **Fuuun Bakumatsuden** — somada ao endurecimento upstream no `PS2Recomp-Next` (**Fase 11D**): suporte nativo a segmentos `PT_LOAD` nos 16 KiB de EE Scratchpad (`0x70000000`/`0xF0000000`) em `ElfImage` e `Ps2VmRuntime`, cabeçalho portável de pragmas de diagnóstico nos shards C++20 do `SsaLifterEmitter` para compilação limpa sob `-Werror`/`/WX` sem overrides por jogo e correção canônica da ordem de bytes RGBA8 (`pack_rgba`) no `NativeMenuKit::render` em paridade com `GsPrimitiveUiDrawer`. | **19/19 suítes CTest verdes (`0` warnings `-Werror`, `0` erros Vulkan Validation)** com regressões de Scratchpad `PT_LOAD` (BSS + payload + KSEG3 + rejeição 20 KiB), shards `-Wall -Wextra -Wconversion -Werror` out-of-the-box e RGBA8 `NativeMenuKit`; QA visual `ps2_next_host --postfx ultra --hdr scrgb` `PASS` em `av_check_dump` e `av_verify_visual`. | `neon-high` |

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
│   ├── host/            # Sdl3VkHost, FrameGraph (HDR10/scRGB, SmoothMotion), postfx_profile.hpp, AudioSink, QaDump, BenchHarness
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
└── tests/               # 19 suítes CTest (incl. ps2_nextgen_postfx_tests.cpp, ps2_phase9a_perf_splitrate_tests.cpp e ps2_phase9b_visual_audio_bc7_tests.cpp), benchmarks headless e integração Vulkan/IOP/Kernel
```

---

## 6. Metas Quantitativas Inegociáveis ("Definition of Done")

1. **Zero Dependência Legada:** nenhum header, biblioteca ou ferramenta do `PS2Recomp` antigo presente na árvore de build.
2. **Velocidade de Build e Iteração:** análise + emissão C++20 de um ELF comercial de ~10.000 funções em `< 2,0 s` sem Ghidra; linkagem final com LTO sem unidades `/Od` gigantes.
3. **Eficiência de GPU (Escala 6x / 4K):** `>= 85%` dos pixels resolvidos via Hardware ROP nativo, `<= 10` RenderPasses por quadro e `<= 20` barreiras `Graphics <-> Compute` por quadro.
4. **Eficiência de CPU Multi-Core:** `0` branches em loads/stores de RAM e Scratchpad, `< 20 ns` por switch de thread EE, `< 0,15 ms/f` de custo combinado IOP+SPU2 fora da thread EE e **quadro total mais rápido que o `PCSX2 Vulkan` na mesma máquina** (`< 3,0 ms/f` em Busin 1 6x e `< 5,0 ms/f` em Busin 0 Town/B1F 6x).

---

## 7. Especificação Técnica Detalhada da Fase 3 — IOP Híbrido Real + SPU2 AVX2 Completo

Esta seção fixa os contratos C++20, o mapa de arquivos, os orçamentos de CPU/latência por módulo e a matriz de verificação das Partes A e B da **Fase 3** (zero dependências de terceiros, compilação limpa com `0` warnings sob `-Werror`).

### 7.1 Mapa Completo de Arquivos e Orçamentos de CPU/Latência

| Módulo / Arquivo | Parte | Responsabilidade Principal | Orçamento de CPU / Latência |
| :--- | :---: | :--- | :--- |
| `include/common/deflate_codec.hpp`<br>`src/common/deflate_codec.cpp` | 3A | Codec RFC 1951 DEFLATE (tabela rápida 9-bit + Huffman canônico) & RFC 1950 Zlib (Adler-32 + CRC-32), `inflate_raw_deflate_into` zero-alloc para CHD e compressor LZ77 + Fixed Huffman/Stored. | `< 0,15 ms` por hunk CHD `16 KiB` em cache miss; `0` alocações no hot path `inflate_raw_deflate_into`. |
| `include/iop_hle/iop_core.hpp`<br>`src/iop_hle/iop_core.cpp` | 3A | RAM IOP `2 MiB` (`0x00200000`) + Scratchpad `1 KiB` (`0x1F800000`), `page_generation_[512]` (páginas `4 KiB`), INTC (`I_STAT` write-AND, `I_MASK`, `I_CTRL`), DMAC 14 canais (`ch 4/7` SPU2, `ch 9/10` SIF0/1), Timers `0..5` (`36,864 MHz`), gancho MMIO SPU2 `16-bit`, kernel cooperativo IOP e tabela pré-linkada `O(1)` (`stub_thunk_map_[524288]`) para 20 bibliotecas Sony IOP. | `< 5 ns` por despacho de importação `O(1)` (zero varredura em RAM); `< 0,01 ms/f` de manutenção de timers/kernel. |
| `include/iop_hle/irx_loader.hpp`<br>`src/iop_hle/irx_loader.cpp` | 3A | Carregador ELF32-MIPS `.IRX` (`ET_REL`/`ET_EXEC`/`0xFF80`/`0xFF81`), `.iopmod` (`0x70000080`), relocações `R_MIPS_NONE/16/32/REL32/26/HI16+LO16/GPREL16/PC16`, detecção/link automático `0x41C00000`/`0x41E00000`, `module_start(argc, argv)` e parser `IOPRP` `ROMDIR` (Fast-HLE para módulos padrão da BIOS + carga automática de `.IRX` customizados). | Carga fria `< 1,0 ms` por `.IRX` / imagem `IOPRP`; zero custo por quadro após residência. |
| `include/iop_hle/r3000a_mini_jit.hpp`<br>`src/iop_hle/r3000a_mini_jit.cpp` | 3A | ISA MIPS I R3000A completa (32 bits, `LWL/LWR/SWL/SWR`, load-delay e branch-delay exatos, `DIV`/`DIVU` sem `#DE`, `COP0`), interpretador de referência determinístico e Mini-JIT Win64 x86-64 em buffer `4 MiB` (`VirtualAlloc` + `FlushInstructionCache`), lookup `O(1)` em 2 níveis (512 páginas `4 KiB`), fast-path inline de RAM com bump de `page_generation_` + saída imediata em SMC intra-bloco e dobramento estático de load-delay. | `>= 10x–20x` speedup sobre o interpretador em laços quentes; `< 0,04 ms/f` em drivers `.IRX` de áudio/streaming. |
| `include/iop_hle/cdvd_vfs.hpp`<br>`src/iop_hle/cdvd_vfs.cpp` | 3A | Leitor de disco `.ISO` (`2048 B`), `.BIN/.CUE` (`2352 B` Mode 1 e Mode 2 XA Form 1/2) e `.CHD` v5 (`MComprHD`, mapas comprimidos/não-comprimidos, `cdzl`/`zlib`/`defl` com cache LRU `O(1)` de 64 hunks), índice ISO-9660 `O(1)` por `XXH3-64` e **Mod/L10N Host Overlay VFS** com LBAs virtuais `>= 0x00400000u`. | `< 1 µs` por `search_file`; `< 0,02 ms` por leitura em cache LRU; `0` alocações em leituras sequenciais de hunks. |
| `include/iop_hle/mc_pad_hle.hpp`<br>`src/iop_hle/mc_pad_hle.cpp` | 3A | `McServHle`: cartão `.ps2` `8 MiB` (`16.384 × 528 B`) com ECC Hamming `128 B` (SEC-DED, 4×3 B na área spare), filesystem PS2 (superblock, FAT, diretórios, wildcards) + modo **Virtual Folder Card** para compartilhamento entre títulos; `PadManHle`: seq-lock lock-free `2 × 4` DualShock 2 (`0x41`/`0x73`/`0x79`, 12 pressões, atuadores) + sincronização DMA VBlank `32 B`. | `< 1 µs` por sincronização VBlank `PadMan`; `< 0,02 ms` por operação de página `McServ`. |
| `include/iop_hle/spu2_avx2.hpp`<br>`src/iop_hle/spu2_avx2.cpp` | 3B | `Spu2VoiceBankSoA` 48 vozes (2 Cores × 24 vozes) em layout `SoA` alinhado a 32 B para AVX2: decodificação PS-ADPCM, interpolação Gaussiana 4-tap oficial PS2, envelope ADSR em hardware, Pitch Modulation, gerador Noise, Reverb IIR hardware PS2 vetorizado, *early-skip* de vozes silenciosas, MMIO `0x1F900000..0x1F9007FF` e tap IEEE Float32 `48 kHz` pré-limiter para `agy-vision`. | `< 0,08 ms/f` (`800` frames/quadro @ `48 kHz` NTSC com 48 vozes + Reverb ativos). |
| `include/iop_hle/iop_subsystem.hpp`<br>`src/iop_hle/iop_subsystem.cpp` | 3B | Fachada unificada ligando `IopCore`, `IrxLoader`, `R3000aMiniJit`, `CdvdVfs`, `McServHle`, `PadManHle` e `Spu2Avx2` ao barramento SIF0/SIF1 e DMAC ch 4/7/9/10. | Orçamento combinado Thread 3: **`< 0,15 ms/f`** (IOP/IRX + Fast-HLE + SPU2 AVX2). |
| `include/iop_hle/iop_async_service.hpp`<br>`src/iop_hle/iop_async_service.cpp` | 3B | Integração real da Thread 3 (`SpscRingQueue` lock-free) roteando RPCs SIF (`CDVD`, `McServ`, `PadMan`, `LibSd`, `.IRX` customizados) e streaming de áudio para `IopSubsystem`. | Zero bloqueio na Thread 1 (EE); latência de fila SPSC `< 200 ns`. |
| `include/ee/savestate.hpp`<br>`src/ee/savestate.cpp` | 3B | Extensão `PS2S` v1.1 adicionando chunks opcionais `IOPM` (RAM `2 MiB`, Scratchpad, registros HW, estado R3000A, kernel IOP) e `SPU2` (RAM `2 MiB`, 48 vozes, Reverb) mantendo retrocompatibilidade estrita com snapshots `PS2S` v1.0. | `< 2,0 ms` adicionais de serialização/restauração LZ4 + `XXH3-64`. |
| `tests/ps2_iop_irx_jit_tests.cpp`<br>`tests/ps2_spu2_avx2_tests.cpp` | 3A / 3B | Suíte CTest #9 (DEFLATE, `.IRX`/`IOPRP`, Mini-JIT bit-exato + speedup, `CdvdVfs` ISO/BIN/CHD/Overlay, `McServ` ECC + `PadMan`) e Suíte CTest #10 (SPU2 AVX2, ADPCM, ADSR, Reverb, tap `48 kHz`, `PS2S` v1.1). | Execução total `< 3 s` em Release; `0` warnings sob `-Werror`. |

### 7.2 Contratos de Interface C++20

#### 7.2.1 `R3000aState` e `R3000aMiniJit` (`ps2::iop`)
```cpp
enum class JitMode : uint8_t { ForceInterpreter = 0, TieredX64 = 1 };

struct alignas(64) R3000aState {
    uint32_t gpr[32]{};
    uint32_t hi = 0, lo = 0, pc = 0, next_pc = 4;
    uint32_t cop0_sr = 0, cop0_cause = 0, cop0_epc = 0;
    uint32_t in_branch_delay = 0;
    uint32_t load_delay_reg = 0, load_delay_val = 0;
    uint32_t halted = 0, reserved_pad = 0;
    int64_t  cycle_budget = 0;
    uint64_t total_cycles = 0;
};

using JitBlockFn = uint32_t (*)(R3000aState* state, IopCore* core, uint8_t* iop_ram) noexcept;
```
- **Invariantes:**
  - `gpr[0]` permanece rigidamente `0` em ambos os modos; `DIV`/`DIVU` com divisor `0` ou `INT32_MIN / -1` seguem a semântica hardware R3000A sem jamais disparar `#DE` em x86-64.
  - Blocos JIT só entram com `in_branch_delay == 0 && load_delay_reg == 0`; load-delay interno é dobrado estaticamente via registrador dedicado e load-delay residual na fronteira de saída é gravado em `state.load_delay_{reg,val}`.
  - Tabela de blocos em 2 níveis (`512` páginas `4 KiB` alocadas sob demanda, `1024` entradas/página) armazena `{fn, expected_start_gen, end_page_idx, expected_end_gen, insn_count, exec_count}` e invalida em `O(1)` ao detectar divergência com `IopCore::page_generation_`. Lojas inline na mesma página de código saem do bloco imediatamente após a escrita (SMC intra-bloco bit-exato).

#### 7.2.2 `IopCore`, Linker `O(1)` (`0x41C00000` / `0x41E00000`) e `IrxLoader` (`ps2::iop`)
```cpp
using HleImportFn = void (*)(IopCore& core, R3000aState& state, uint16_t ordinal);

class IopCore {
public:
    static constexpr std::size_t kRamSize      = 2u * 1024u * 1024u; // 2 MiB
    static constexpr std::size_t kScratchSize  = 1024u;              // 1 KiB
    static constexpr std::size_t kPageCount    = 512u;               // 4 KiB pages
    static constexpr uint64_t    kClockHz      = 36864000ULL;        // 1/8 EE clock

    [[nodiscard]] uint16_t lookup_stub_thunk(uint32_t phys_addr) const noexcept; // O(1) em stub_thunk_map_[phys >> 2]
    bool register_export_table(uint32_t table_phys);                             // 0x41C00000 (major match, maior minor vence)
    bool link_import_table(uint32_t table_phys);                                 // 0x41E00000 -> popula stub_thunk_map_
    void set_spu2_mmio_callbacks(Spu2MmioCallbacks cb) noexcept;                 // 0x1F900000..0x1F9007FF
    void step_timers(uint32_t iop_cycles) noexcept;
};
```
- **20 Bibliotecas Sony IOP HLE Integradas:** `sysmem`, `heaplib`, `loadcore`, `intrman`, `thbase`, `thsemap`, `thevent`, `thmsgbx`, `thfpool`, `thvpool`, `timrman`, `vblank`, `sysclib`, `stdio`, `ioman`, `modload`, `sifman`, `sifcmd` (incluindo `sceSifRpcLoop` cooperativo não-bloqueante), `cdvdman` e `libsd`.
- **`IrxLoader`:** valida ELF32-MIPS (`EM_MIPS=8`, `ET_REL`/`ET_EXEC`/`0xFF80`/`0xFF81`), extrai `.iopmod` (`0x70000080`), aplica `R_MIPS_NONE/16/32/REL32/26/HI16+LO16` (com fila de múltiplos `HI16` consecutivos e correção de sinal `+0x8000` para o `LO16` com sinal), `R_MIPS_GPREL16` e `R_MIPS_PC16`, linka tabelas `0x41C00000`/`0x41E00000` e executa `module_start(argc, argv)` via `R3000aMiniJit`. O parser `IOPRP` varre `ROMDIR` a partir de `"RESET"`, marca drivers padrão da BIOS (`CDVDMAN`, `CDVDFSV`, `MCMAN`, `MCSERV`, `PADMAN`, `MTAPMAN`, `SIO2MAN`) como atendidos pelo Fast-HLE nativo e carrega automaticamente `.IRX` customizados embutidos.

#### 7.2.3 Fast-HLE `CdvdVfs`, `McServHle` e `PadManHle` (`ps2::iop`)
- **`CdvdVfs`:** monta `.ISO` (`2048 B`), `.BIN/.CUE` (`2352 B` Mode 1 / Mode 2 XA Form 1 `2048 B` e Form 2 `2324 B`) e `.CHD` v5 (`MComprHD`, header `124 B` big-endian, mapas comprimidos/não-comprimidos, hunks `cdzl`/`zlib`/`defl` decodificados via `inflate_raw_deflate_into` em cache LRU `O(1)` de `64` hunks). Índice ISO-9660 (PVD setor `16`) mapeado em tabela hash por `XXH3-64` sobre caminho canônico PS2 (sem `cdrom0:`, `\`→`/`, maiúsculas, sem `;1`). `mount_overlay_dir` substitui arquivos existentes ou cria novos atribuindo LBAs virtuais contíguos `>= 0x00400000u` (arquivos L10N expandidos jamais colidem com setores da ISO original).
- **`McServHle`:** imagem `.ps2` de `8 MiB` (`16.384 × 528 B = 8.650.752 B`) com ECC Hamming Sony de `128 B` (3 B por quarto de página = 12 B no spare area, detecção de 2 bits e correção automática de 1 bit), operações `format_card`, `verify_page_ecc`, `open/close/read/write/seek/mkdir/getdir` (wildcards `*`/`?`), `remove`, `getinfo` e `flush`, além de `mount_folder_card(port, slot, dir)` para diretórios virtuais no host (importação cross-título ex.: `Busin 1 -> Busin 0`).
- **`PadManHle`:** `2` portas × `4` slots com `DualShock2PadState` protegido por seq-lock atômico (zero mutex no caminho crítico). `vblank_dma_sync(ee_rdram, rdram_bytes)` grava o pacote DMA de `32 B` diretamente na RDRAM EE (`[0]=status 0x00/0xFF`, `[1]=mode 0x41/0x73/0x79`, `[2]=0x5A`, `[3..4]=botões active-low LE16`, `[5..8]=rx,ry,lx,ly`, `[9..20]=12 pressões`, `[21..31]=0`) e expõe estado atômico dos atuadores de vibração.

#### 7.2.4 `Spu2VoiceBankSoA` & `Spu2Avx2` (Contrato Parte 3B)
```cpp
struct alignas(32) Spu2VoiceBankSoA {
    static constexpr std::size_t kTotalVoices = 48u; // Core 0 (0..23) + Core 1 (24..47)
    alignas(32) uint32_t pitch_step[kTotalVoices]{}; // 4.12 fixed-point (0x1000 == 48 kHz)
    alignas(32) uint32_t phase_fp[kTotalVoices]{};
    alignas(32) int32_t  env_level[kTotalVoices]{};  // 15-bit hardware ADSR (0..0x7FFF)
    alignas(32) float    vol_l[kTotalVoices]{};
    alignas(32) float    vol_r[kTotalVoices]{};
    alignas(32) uint32_t active_mask[2]{};           // bitmask Core 0 / Core 1 para early-skip
};
```
- **Invariantes Parte 3B:** 2 MiB SPU2 RAM (`0x00200000` bytes), MMIO `16-bit` em `0x1F900000..0x1F9007FF` conectado via `IopCore::set_spu2_mmio_callbacks`, DMAC ch 4/7 alimentando SPU2 RAM, interpolação Gaussiana 4-tap PS2 vetorizada em grupos de 8 vozes AVX2, Reverb IIR hardware por Core (IIR/Comb/Allpass em SPU2 RAM) e anel de captura IEEE Float32 `48 kHz` pré-limiter pronto para auditoria `AUD_*` no `agy-vision`.

### 7.3 Matriz de Verificação (Suítes CTest #9 e #10)

| Suíte CTest | Caso de Teste | Critério Objetivo de Aceite |
| :--- | :--- | :--- |
| **`ps2_iop_irx_jit_tests`** *(Suíte #9 — Parte 3A)* | **1. `DeflateCodec`** | Round-trip vazio, pequeno, RLE repetitivo e `128 KiB` pseudo-aleatório em raw DEFLATE (`inflate_raw_deflate` + `inflate_raw_deflate_into` zero-alloc) e Zlib RFC 1950; rejeição determinística de streams truncados, Huffman inválido e Adler-32 corrompido. |
| **`ps2_iop_irx_jit_tests`** | **2. `IrxLoaderAndO1Imports`** | ELF32-MIPS `.IRX` real em memória com `.iopmod`, `.text`/`.data`/`.bss`, `R_MIPS_HI16`+`R_MIPS_LO16` negativo, `R_MIPS_26`, `R_MIPS_32`, export `0x41C00000`, imports `0x41E00000` (`sysmem`, `thsemap`, `sysclib`, `sifcmd`) e imagem `IOPRP` `ROMDIR` (`RESET` + `CDVDMAN` interceptado + `.IRX` customizado); valida relocações, despacho `O(1)` e registro `sceSifRegisterRpc`. |
| **`ps2_iop_irx_jit_tests`** | **3. `R3000aMiniJitBitExactAndSpeedup`** | Programa R3000A cobrindo ALU/shifts, `MULT`/`DIV`/`DIVU` (`INT32_MIN/-1` e `/0`), `LWL`/`LWR`/`SWL`/`SWR`, load-delay + load-delay cancelado, branch-delay, SMC invalidando página JIT no meio da execução e callouts HLE; assert de **100% bit-exatidão** em `GPR[0..31]`, `HI/LO`, `PC`, ciclos e `XXH3-64` dos `2 MiB` de RAM entre `ForceInterpreter` e `TieredX64`, com speedup medido `>= 10x`. |
| **`ps2_iop_irx_jit_tests`** | **4. `CdvdVfsIsoBinChdAndOverlay`** | Montagem e leitura multi-setor de `.ISO` (`2048 B`), `.BIN` Mode 2 XA Form 1 (`2352 B`) e `.CHD` v5 comprimido (`cdzl` DEFLATE); overlay L10N no host com arquivo expandido retornando tamanho novo + LBA virtual `>= 0x00400000u` sem corromper arquivos adjacentes da ISO. |
| **`ps2_iop_irx_jit_tests`** | **5. `McServEccAndPadManLockFree`** | Formatação `.ps2` `8 MiB`, verificação e correção de erro de 1 bit + detecção de 2 bits no ECC Hamming `528 B`, escrita/leitura/wildcard `/BISLPS-62098/SAVE01.BIN`, modo Virtual Folder Card (`Busin 1 -> Busin 0`) e layout exato do pacote DMA `32 B` DualShock 2 `0x79` em RDRAM EE. |
| **`ps2_spu2_avx2_tests`** *(Suíte #10 — Parte 3B)* | **1. `AdpcmAndGaussian`** | Decodificação PS-ADPCM 16 B→28 amostras (filtros `0..4` + loop flags) e interpolação Gaussiana 4-tap com paridade exata contra referência escalar. |
| **`ps2_spu2_avx2_tests`** | **2. `AdsrPmonNoiseReverb`** | Curvas hardware ADSR (Attack/Decay/Sustain/Release), Pitch Modulation entre vozes adjacentes, LFSR Noise e resposta ao impulso do Reverb IIR PS2. |
| **`ps2_spu2_avx2_tests`** | **3. `Avx2ThroughputAndQaTap`** | 48 vozes ativas + Reverb gerando `800` frames @ `48 kHz` em `< 0,08 ms/f` (zero clipping/NaN/DC offset no tap IEEE Float32 `48 kHz`, pronto para `agy-vision` `AUD_*`). |
| **`ps2_spu2_avx2_tests`** | **4. `IopSubsystemAndPs2sV11`** | Fluxo end-to-end `IopAsyncService` + `IopSubsystem` (SIF RPC assíncrono para CDVD/MC/Pad/IRX) e round-trip determinístico `PS2S` v1.1 (`IOPM` + `SPU2` + retrocompatibilidade v1.0). |

---

## 8. Especificação Técnica Detalhada da Fase 4 — Analisador ELF Sem Ghidra & Lifter R5900/VU0 SSA

A Fase 4 elimina completamente a dependência de ferramentas externas lentas (Ghidra/Java) e entrega o pipeline nativo completo de recompilação estática AOT do Emotion Engine (R5900 128-bit + MMI + COP0/COP1 + VU0 Macro) e fallback dinâmico de microcódigo VU0/VU1, cumprindo o orçamento global de **`< 2,0 s`** para análise + emissão C++20 LTO-ready de ELFs comerciais *stripped* (`>= 10.000` funções).

### 8.1 Mapa Completo de Arquivos e Orçamentos

| Módulo / Arquivo | Parte | Responsabilidade Principal | Orçamento de CPU / Latência |
| :--- | :---: | :--- | :--- |
| `include/recomp/r5900_decoder.hpp`<br>`src/recomp/r5900_decoder.cpp` | 4A | Decodificador completo zero-dependências da ISA R5900 128-bit (MIPS III/IV 64-bit, `MULT`/`MULT1`/`DIV1`/`MADD1`, `SA`/`QFSRV`, `MMI0..MMI3` SIMD 128-bit, `COP0`, `COP1` FPU não-IEEE 754 com `FPU_ACC`/`RSQRT.S`/`CVT.W.S` saturante e `COP2` VU0 Macro), metadados estáticos de CFG e máscaras 128-bit (`reads_128_mask`/`writes_128_mask`), além do interpretador de referência determinístico `R5900RefInterpreter` sobre `EEContext` + `FastMemArena` + `EeKernel`. | `< 15 ns` por instrução decodificada (`0` alocações); oráculo bit-exato para validação cruzada da Parte 4B. |
| `include/recomp/elf_analyzer.hpp`<br>`src/recomp/elf_analyzer.cpp` | 4A | Carregador ELF32-MIPS (`ElfImage`, segmentos `PT_LOAD`, `.reginfo`, descoberta automática de `$gp` em `_start` quando *stripped*), analisador CFG multi-passada com *backward-slice Value-Set Analysis* (VSA) para tabelas de salto `switch` (`JR $reg`), scanner de vtables/ponteiros de função em `.rodata`/`.data`, descoberta de prólogos em lacunas + separação de *tail-calls*, banco de syscalls Sony EE (positivos e negativos `i*`) + assinaturas mascaradas PS2SDK/libc e fusão opcional de CSV do Ghidra. | **`< 0,25 s`** em ELF *stripped* de `10.000` funções (`< 0,5 s` teto de CI em ELFs comerciais como `SLPM_620.98` e `SLPM_653.78`). |
| `tests/ps2_elf_cfg_ssa_tests.cpp` | 4A | Suíte CTest #11: ELF sintético 100% *stripped* (recuperação `$gp`, tabela `switch` 7 vias, vtable 4 entradas, *tail-call*, 5 syscalls EE incluindo `i*` negativo, padrões PS2SDK e override CSV), programa R5900+MMI+COP1+VU0 no `R5900RefInterpreter` e benchmark real nos ELFs comerciais *stripped* (`SLPM_620.98` e `SLPM_653.78`) quando presentes em disco. | Execução total `< 2 s` em Release; `0` warnings sob `-Werror`. |
| `include/ee/r5900_runtime_ops.hpp` | 4B | Primitivas inline `[[gnu::always_inline]]` de runtime para código AOT gerado: MMI 128-bit AVX2/SSE4.1, multiplicação/divisão dual-pipeline (`LO/HI/LO1/HI1`), `LWL/LWR/LDL/LDR/SWL/SWR/SDL/SDR`, COP1 não-IEEE 754 (`vu_clamp_finite_scalar`, `CVT.W.S` saturante) e VU0 Macro vetorizado. | Zero chamadas de função em hot-path; dobramento direto para instruções x86-64/SSE/AVX2 pelo Clang. |
| `include/recomp/ssa_lifter_emitter.hpp`<br>`src/recomp/ssa_lifter_emitter.cpp` | 4B | Lifter R5900/VU0 SSA e emissor C++20 multi-shard LTO-ready: promoção automática de GPRs escalares `uint64_t` vs vetoriais `__m128i` guiada por `live_128_gprs`, dobramento estático de acessos MMIO (`0x1000xxxx`/`0x1200xxxx`) para chamadas diretas ao `MmioBus` (evitando traps VEH), inserção de `consume_cycles(superblock_cycles, pc)` apenas em *back-edges*/chamadas e registro em lote `O(1)` na `FlatFnTable`. | **`< 1,5 s`** de emissão C++20 multi-shard para `10.000` funções; `< 2,0 s` combinado (Análise + Emissão). |
| `tools/ps2_next_recomp/main.cpp` | 4B | CLI `ps2_next_recomp`: recebe ELF PS2 (com overrides CSV opcionais), executa `ElfAnalyzer` + `SsaLifterEmitter`, grava shards C++20 + tabela de registro `FlatFnTable` + relatório JSON de cobertura (funções, jump tables, syscalls, SDK matches). | Execução ponta a ponta `< 2,0 s` sem Ghidra/Java. |
| `include/vif_vu1/vu1_micro_jit.hpp`<br>`src/vif_vu1/vu1_micro_jit.cpp` | 4B | Executor dinâmico de fallback para microcódigo VLIW VU0/VU1 modificado/gerado em tempo de execução (*runtime-patched* não coberto pelo AOT estático), preservando estritamente `ScopedPs2Mxcsr` (FTZ/DAZ/RZ), latências de pipeline e `XGKICK`. | Fallback transparente `< 0,1 ms` por microprograma dinâmico; zero stalls no caminho AOT estático. |
| `tests/ps2_r5900_vu0_lifter_tests.cpp` | 4B | Suíte CTest #12: compilação/validação cruzada do código emitido pelo `SsaLifterEmitter` contra `R5900RefInterpreter` (64-bit, MMI 128-bit, COP1, VU0 Macro, MMIO folding, `FlatFnTable` batch) + testes do `Vu1MicroJit` dinâmico. | Execução total `< 3 s` em Release; `0` warnings sob `-Werror`. |

### 8.2 Contratos de Interface C++20

#### 8.2.1 `R5900DecodedInsn`, `R5900Decoder` e `R5900RefInterpreter` (`ps2::recomp`)
```cpp
struct R5900DecodedInsn {
    uint32_t pc              = 0;
    uint32_t raw             = 0;
    R5900Op  op              = R5900Op::Invalid;
    uint8_t  rs              = 0;
    uint8_t  rt              = 0;
    uint8_t  rd              = 0;
    uint8_t  sa              = 0;
    int16_t  imm_s16         = 0;
    uint16_t imm_u16         = 0;
    uint32_t target26        = 0;
    uint8_t  cop_fmt         = 0;
    uint8_t  vu_dest_mask    = 0; // bits [3:0] = X,Y,Z,W (PS2 bit24..21)
    uint8_t  bc              = 0; // broadcast lane 0..3 (x,y,z,w)
    uint8_t  cycle_cost      = 1;

    bool     is_branch        = false;
    bool     is_branch_likely = false; // anula delay slot quando não tomado
    bool     is_jump          = false;
    bool     is_call          = false; // JAL, JALR, BLTZAL, BGEZAL, BLTZALL, BGEZALL
    bool     is_indirect_jump = false; // JR, JALR
    bool     is_return        = false; // JR $ra
    bool     is_syscall       = false;
    bool     is_trap_or_break = false;

    uint32_t gpr_read_mask   = 0;
    uint32_t gpr_write_mask  = 0;
    uint32_t reads_128_mask  = 0; // bits de GPR que consomem bits [127:64]
    uint32_t writes_128_mask = 0; // bits de GPR que produzem bits [127:64]
};

class R5900Decoder {
public:
    [[nodiscard]] static R5900DecodedInsn decode(uint32_t word, uint32_t pc = 0u) noexcept;
};

class R5900RefInterpreter {
public:
    static uint64_t run(ps2::ee::EEContext& ctx,
                        ps2::ee::FastMemArena& arena,
                        ps2::ee::EeKernel* kernel,
                        uint64_t max_steps,
                        uint32_t stop_pc = 0xFFFFFFFCu);
};
```
- **Invariantes:**
  - `gpr[0]` permanece rigidamente `0`, `vu0_vf[0]` permanece `(0,0,0,1)` e `vu0_vi[0]` permanece `0`.
  - `MULT`/`MULTU`/`MULT1`/`MULTU1`/`MADD`/`MADDU`/`MADD1`/`MADDU1` atualizam tanto `LO/HI` (ou `LO1/HI1`) quanto `rd` quando `rd != 0` (extensão proprietária R5900).
  - `DIV`/`DIVU`/`DIV1`/`DIVU1` nunca disparam `#DE` para divisor zero ou `INT32_MIN / -1`.
  - `COP1` utiliza `ps2::vu1::vu_clamp_finite_scalar`, `vu_div`, `vu_sqrt`, `vu_rsqrt`, acumulador `ctx.fpu_acc` e saturação `CVT.W.S` (`>= 2147483648.0f -> 0x7FFFFFFF`, jamais `0x80000000`).
  - Acessos a `0x1000xxxx`/`0x1200xxxx` roteiam para `arena.mmio()` e `SYSCALL` despacha para `kernel->dispatch_syscall(ctx)`.

#### 8.2.2 `ElfImage`, `RecoveredJumpTable`, `RecoveredFunction` e `ElfAnalysisResult` (`ps2::recomp`)
```cpp
struct ElfImage {
    uint32_t entry_pc       = 0;
    uint32_t reginfo_gp     = 0;
    uint32_t exec_min_vaddr = 0;
    uint32_t exec_max_vaddr = 0;
    // Leitura O(1) sobre segmentos PT_LOAD carregados em RDRAM física (32 MiB)
    [[nodiscard]] bool read32(uint32_t vaddr, uint32_t& out) const noexcept;
    [[nodiscard]] bool is_executable_addr(uint32_t vaddr) const noexcept;
    [[nodiscard]] bool is_loaded_addr(uint32_t vaddr) const noexcept;
};

struct RecoveredJumpTable {
    uint32_t              jr_pc       = 0;
    uint8_t               index_reg   = 0;
    uint32_t              table_vaddr = 0;
    std::vector<uint32_t> targets{};
};

struct BasicBlock {
    uint32_t              start_pc          = 0;
    uint32_t              end_pc            = 0; // exclusivo
    std::vector<uint32_t> successors{};
    bool                  is_loop_header    = false;
    uint32_t              superblock_cycles = 0;
};

struct RecoveredFunction {
    uint32_t                        entry_pc        = 0;
    uint32_t                        end_pc          = 0;
    std::string                     name{};
    bool                            is_syscall_stub = false;
    int32_t                         syscall_id      = 0;
    bool                            is_sdk_match    = false;
    bool                            has_tail_call   = false;
    uint32_t                        live_128_gprs   = 0;
    std::vector<BasicBlock>         blocks{};
    std::vector<RecoveredJumpTable> jump_tables{};
};

struct ElfAnalysisResult {
    bool                           ok                  = false;
    std::string                    error{};
    uint32_t                       entry_pc            = 0;
    uint32_t                       recovered_gp        = 0;
    uint32_t                       main_pc             = 0;
    double                         elapsed_ms          = 0.0;
    std::vector<RecoveredFunction> functions{};
    std::size_t                    total_jump_tables   = 0;
    std::size_t                    total_syscall_stubs = 0;
    std::size_t                    total_sdk_matches   = 0;
};
```
- **Pipeline de 4 Passadas (Sem Ghidra):**
  1. **Passada 1 (Sementes Diretas):** `entry_pc`, símbolos `STT_FUNC` (se não *stripped*), overrides CSV opcionais, alvos diretos de `JAL`/`BLTZAL`/`BGEZAL` e callbacks registrados antes de `CreateThread`/`AddIntcHandler`/`AddDmacHandler`/`SetAlarm`.
  2. **Passada 2 (Scanner `.rodata`/`.data`):** varre palavras alinhadas a 4 B que apontam para faixas executáveis com validação de prólogo R5900 ou sequências contíguas de vtable (`>= 2` ponteiros válidos).
  3. **Passada 3 (CFG Recursivo + VSA Backward-Slice):** percorre blocos básicos respeitando *delay slots* e, em cada `JR $reg` (`$reg != $ra, $zero`), retrocede até 32 instruções (cruzando predecessores) para reconstruir `SLTIU`/`ANDI` (cardinalidade `N`), `SLL 2` + `LUI` + `ADDU/ADDIU/ORI` + `LW` (`table_vaddr`) e injetar os alvos como líderes de blocos intra-função.
  4. **Passada 4 (Lacunas de Prólogo, Tail-Calls e Banco Sony SDK/Syscall):** descobre funções restantes em lacunas executáveis, separa *tail-calls* (`J outra_funcao`), calcula `live_128_gprs` e `superblock_cycles`, reconhece trampolins `SYSCALL` (positivos e negativos `i*`) e aplica assinaturas mascaradas PS2SDK/libc.

#### 8.2.3 `SsaEmitterConfig` e `Vu1MicroJit` (Contratos Parte 4B)
```cpp
struct SsaEmitterConfig {
    uint32_t    functions_per_shard    = 256u;
    bool        promote_scalar_64      = true;  // usa uint64_t local quando !(live_128_gprs & bit)
    bool        fold_static_mmio       = true;  // dobra 0x1000xxxx/0x1200xxxx para MmioBus direto
    bool        emit_cycle_accounting  = true;  // consume_cycles em back-edges/chamadas
    std::string namespace_name         = "ps2_aot";
};

class Vu1MicroJit {
public:
    bool execute_dynamic(ps2::vu1::Vu1Context& ctx,
                         const uint8_t* vu_code_mem,
                         uint32_t start_pc_bytes,
                         uint32_t max_steps = 65536u) noexcept;
};
```

### 8.3 Matriz de Verificação (Suítes CTest #11 e #12)

| Suíte CTest | Caso de Teste | Critério Objetivo de Aceite |
| :--- | :--- | :--- |
| **`ps2_elf_cfg_ssa_tests`** *(Suíte #11 — Parte 4A)* | **1. `StrippedElfCfgJumpTablesAndSdkDb`** | ELF32-MIPS R5900 100% *stripped* (`0` entradas em `.symtab`) contendo `_start` (`$gp = 0x00287FF0`), `main`, tabela `switch` 7 vias em `.rodata`, vtable de 4 ponteiros, função *tail-call*, 5 stubs syscall EE (`CreateThread`, `WaitSema`, `iSignalSema`, `SetGsCrt`, `FlushCache` + `iChangeThreadPriority` negativo `-0x2A`) e padrões Sony SDK (`sceDmaGetChan`, `memclr`); valida recuperação de 100% das entidades sem Ghidra + fusão de CSV opcional. |
| **`ps2_elf_cfg_ssa_tests`** | **2. `R5900MmiCop1Vu0DecoderAndRefInterpreter`** | Execução determinística no `R5900RefInterpreter` (`FastMemArena` + `EeKernel`) cobrindo `DADDU`/`DSLL32`/`LD`/`SD`/`MULT`(`rd`+`LO`)/`MADD1`, `BNEL` (anulação de delay slot quando não tomado), `LQ`/`SQ` + MMI (`PADDW`, `PEXTLW`, `PPACH`, `PMAXH`, `PCPYLD`, `PMADDUW`, `QFSRV`), COP1 não-IEEE 754 (`ADDA.S`, `MADDA.S`, `MSUB.S`, `RSQRT.S`, `CVT.W.S` saturante `0x7FFFFFFF`), VU0 Macro 4×4 (`LQC2`, `VMULAx`, `VMADDAy/z`, `VMADDw`, `VCLIPw`, `SQC2`) e verificação das máscaras `reads_128_mask`/`writes_128_mask`. |
| **`ps2_elf_cfg_ssa_tests`** | **3. `CommercialStrippedElfsBenchmarkIfPresent`** | Quando `SLPM_620.98` (*Busin 1*) e `SLPM_653.78` (*Busin 0*) existem em disco, analisa ambos sem Ghidra em **`< 0,5 s`** cada, recuperando `$gp` (`0x005A9AF0` em Busin 1), `>= 2.500` funções/ELF, `>= 25` tabelas `switch` VSA/ELF e dezenas de syscalls/SDK Sony; pula graciosamente com `[INFO]` em máquinas CI limpas. |
| **`ps2_r5900_vu0_lifter_tests`** *(Suíte #12 — Parte 4B)* | **1. `SsaLifterParityVsInterpreter`** | Paridade bit-a-bit entre código C++20 emitido pelo `SsaLifterEmitter` (com promoção escalar 64-bit vs `__m128i` e registro em lote `FlatFnTable`) e `R5900RefInterpreter` em R5900, MMI, COP1 e VU0 Macro. |
| **`ps2_r5900_vu0_lifter_tests`** | **2. `StaticMmioFoldingAndSharding`** | Dobramento estático de acessos `0x1000xxxx`/`0x1200xxxx` sem traps VEH, emissão multi-shard `< 1,5 s` e validação da CLI `ps2_next_recomp`. |
| **`ps2_r5900_vu0_lifter_tests`** | **3. `Vu1MicroJitDynamicFallback`** | Execução de microcódigo VLIW VU0/VU1 modificado em runtime com paridade contra o compilador AOT estático sob `ScopedPs2Mxcsr` e despacho correto de `XGKICK`. |

---

## 9. Especificação Técnica Detalhada da Fase 5 — Host PC Moderno, Pipeline HD/HDR, Smooth Motion & `--qa-dump`

### 9.1 Mapa Completo de Arquivos e Orçamentos

| Parte | Arquivo(s) | Responsabilidade Principal | Orçamento / Meta |
| :--- | :--- | :--- | :--- |
| **5A** | `include/host/audio_sink.hpp`<br>`src/host/audio_sink.cpp` | `AudioSink`: ring SPSC estéreo Float32 `48 kHz` (`16384` frames), fade cosseno elevado `64` frames (início/fim/underrun), limitador true-peak soft-knee (`> 0.85f`, teto `0.96f`), tap pré-limitador QA, probe dinâmico `SDL3.dll`, WASAPI *event-driven* + `avrt.dll` (`Pro Audio`) e fallback `Null`. | Latência WASAPI `<= 10 ms`, `0` cliques (`AUD_CLICK_POP`), true-peak `< 1.0` (`AUD_TRUE_PEAK_CLIP`), `0` alocação no callback. |
| **5A** | `include/host/pss_ipu_decoder.hpp`<br>`src/host/pss_ipu_decoder.cpp` | `PssDemuxer` (PS2 `.PSS` Program Stream: Pack `0xBA`, Video PES `0xE0..0xEF` + PTS `90 kHz`, Private Stream 1 `0xBD` PCM `0xA0..0xAF` e Sony PS-ADPCM `0x20..0x3F` / `SShd`+`SSbd` -> `48 kHz` Float32) e `Mpeg2IpuDecoder` (ISO/IEC 13818-2 I/P-frames + IPU `IDEC`, VLC B.1..B.15, IDCT `8x8` AVX2, MC half-pel, CSC BT.601 AVX2). | Zero dependência FFmpeg; PSNR `>= 32 dB` em quadros I/P; IDCT+CSC AVX2 `< 0,4 ms/frame` em `640x480`. |
| **5A** | `include/host/qa_dump.hpp`<br>`src/host/qa_dump.cpp` | BLAKE3 oficial em C++20 (`blake3_hash_bytes`/`blake3_hash_file`), `RqaBufHeader` (`RQABUF01`, `64 B`), `QaDumper` (`.rqabuf`, `audio.wav` Float32 `48 kHz`, `manifest.json` schema `1`), `HostCliOptions` (`parse_host_cli`) e `BenchHarness` (`--bench-vblanks` P50/P95/P99 JSON/CSV). | Hash exato vs vetores oficiais BLAKE3; 100% conforme `agy-vision` (`VIS_*`, `AUD_*`). |
| **5A** | `tests/ps2_host_audio_fmv_qa_tests.cpp` | Suíte CTest #13: vetores BLAKE3 + CLI + BenchHarness; AudioSink SPSC/limiter/fade/backends; demux + decodificação MPEG-2 I/P + PS-ADPCM `.PSS`; auditoria `agy-vision.exe check-dump` ponta a ponta. | `13/13` suítes CTest verdes; `0` warnings `-Werror`; exit `0` em `agy-vision.exe`. |
| **5B** | `include/host/vk_frame_graph.hpp`<br>`src/host/vk_frame_graph.cpp`<br>`src/gs_vk/shaders/gs_smooth_motion_me.comp`<br>`src/gs_vk/shaders/gs_smooth_motion_interp.comp`<br>`src/gs_vk/shaders/gs_postfx_hdr_ui.comp` *(substituído por `gs_postfx_dlaa_compose.comp` na Fase 8)* | Frame Graph Vulkan 1.3 semântico (`scene_raw -> depth -> postfx -> smooth_motion -> hdr_tonemap -> ui_compose -> final`), HDR10 PQ / scRGB linear (`paper_white_nits`, `peak_nits`), Smooth Motion compensado por blocos de movimento (ME + warp bidirecional, sem ghosting linear) e preservação rígida de UI pós-FX. | UI sempre pós-tonemap/postfx (`0` bleed `VIS_UI_POSTFX_BLEED`); Smooth Motion `< 0,6 ms` @ 1440p. |
| **5B** | `include/host/vk_swapchain_host.hpp`<br>`src/host/vk_swapchain_host.cpp` | `VkWindowHost` (Win32 / `SDL3.dll` dinâmico com `--hidden-window` e `--headless`) + `VkSwapchainPresenter` (VRR `MAILBOX`/`FIFO_RELAXED`, HDR10 `VK_COLOR_SPACE_HDR10_ST2084_EXT` / scRGB `EXTENDED_SRGB_LINEAR_EXT`, resize sem stall). | Abertura/resize determinístico e `--hidden-window` sem roubar foco. |
| **5B** | `tools/ps2_next_host/main.cpp`<br>`tests/ps2_host_swapchain_hdr_tests.cpp` | Executável standalone do host (`--qa-dump`, `--bench-vblanks`, `--upscale`, `--widescreen`, `--hdr`, `--smooth-motion`, `--pss`, `--hd-pack`) e Suíte CTest #14 (Frame Graph, HDR10/scRGB, Smooth Motion e swapchain headless/hidden-window). | `14/14` suítes CTest verdes; app standalone aprovado pelo `agy-vision` e `PerformanceHelper`. |

### 9.2 Contratos de Interface C++20

#### 9.2.1 `AudioSink` (`include/host/audio_sink.hpp`)
```cpp
namespace ps2::host {
enum class AudioBackendKind : uint8_t { Auto = 0, Sdl3Dynamic = 1, WasapiLowLatency = 2, Null = 3 };

struct AudioSinkConfig {
    uint32_t         sample_rate       = 48000u;
    uint32_t         ring_frames       = 16384u;
    AudioBackendKind preferred_backend = AudioBackendKind::Auto;
    bool             enable_qa_tap     = false;
    uint32_t         qa_tap_max_frames = 48000u * 10u;
};

class AudioSink {
public:
    bool initialize(const AudioSinkConfig& cfg);
    void shutdown() noexcept;
    std::size_t push_stereo_f32(const float* interleaved_lr, std::size_t frames) noexcept;
    std::size_t push_stereo_s16(const int16_t* interleaved_lr, std::size_t frames) noexcept;
    std::size_t pull_render_frames(float* out_lr, std::size_t frames) noexcept;
    void drain_qa_tap(std::vector<float>& out_interleaved_lr);
    [[nodiscard]] AudioBackendKind active_backend() const noexcept;
    [[nodiscard]] uint64_t underrun_count() const noexcept;
};
} // namespace ps2::host
```

#### 9.2.2 `PssDemuxer` & `Mpeg2IpuDecoder` (`include/host/pss_ipu_decoder.hpp`)
```cpp
namespace ps2::host {
struct DecodedVideoFrame {
    uint32_t             width               = 0;
    uint32_t             height              = 0;
    uint64_t             pts_90khz           = 0;
    bool                 is_keyframe         = false;
    uint8_t              picture_coding_type = 1; // 1=I, 2=P
    std::vector<uint8_t> rgba8{};
};

class PssDemuxer {
public:
    bool demux_memory(const uint8_t* data, std::size_t size, PssDemuxResult& out) const;
    bool demux_file(const std::string& path, PssDemuxResult& out) const;
};

class Mpeg2IpuDecoder {
public:
    void reset() noexcept;
    bool decode_stream(const uint8_t* es_data, std::size_t es_size,
                       std::vector<DecodedVideoFrame>& out_frames, uint64_t default_pts_90khz = 0);
    bool decode_ipu_idec_block(const uint8_t* bitstream, std::size_t bit_offset, std::size_t total_bits,
                               uint32_t qsc, uint8_t dtd, uint8_t sgn, uint8_t dte, uint8_t ofm,
                               std::size_t& out_bits_consumed, std::array<uint8_t, 16 * 16 * 4>& out_rgba8);
    static void idct_8x8_avx2(int16_t block[64]) noexcept;
    static void csc_ycbcr420_to_rgba8_avx2(const uint8_t* y, uint32_t y_stride,
                                           const uint8_t* cb, const uint8_t* cr, uint32_t c_stride,
                                           uint32_t width, uint32_t height,
                                           uint8_t* out_rgba8, uint32_t out_stride_bytes) noexcept;
};
} // namespace ps2::host
```

#### 9.2.3 `HostCliOptions`, `QaDumper` (`RQABUF01`) & `BenchHarness` (`include/host/qa_dump.hpp`)
```cpp
namespace ps2::host {
struct alignas(8) RqaBufHeader {
    uint8_t  magic[8];        // "RQABUF01"
    uint32_t width;
    uint32_t height;
    uint32_t row_pitch_bytes;
    uint16_t pixel_format;    // RqaPixelFormat
    uint16_t semantic;        // RqaSemantic
    uint32_t frame_index;
    float    scale_factor;
    float    depth_near;
    float    depth_far;
    uint32_t flags;
    uint32_t reserved_pad;
    uint64_t payload_bytes;   // offset 48
    uint64_t reserved_hash;   // offset 56
};
static_assert(sizeof(RqaBufHeader) == 64);

[[nodiscard]] std::string blake3_hash_bytes(const void* data, std::size_t size);
[[nodiscard]] bool blake3_hash_file(const std::string& path, std::string& out_hex);
bool parse_host_cli(int argc, const char* const* argv, HostCliOptions& out_opts, std::string& out_error);
} // namespace ps2::host
```

#### 9.2.4 `VkFrameGraph`, `VkWindowHost` & `VkSwapchainPresenter` (Contratos Parte 5B)
```cpp
namespace ps2::host {
enum class HdrOutputMode : uint8_t { Sdr = 0, Hdr10 = 1, ScRgb = 2 };
enum class SmoothMotionMode : uint8_t { Off = 0, On = 1, Auto = 2 };

struct SmoothMotionConfig {
    SmoothMotionMode mode              = SmoothMotionMode::Off;
    uint32_t         target_fps        = 120u;
    float            scene_cut_thresh  = 0.35f; // fallback seguro apenas em corte duro de câmera
    bool             protect_ui_plane  = true;  // exclui ui_plane da compensação de movimento
};

class VkFrameGraph { /* scene_raw -> depth -> postfx -> smooth_motion -> hdr_tonemap -> ui_compose -> final */ };
class VkWindowHost { /* Win32 + SDL3.dll dinâmico, suporta --hidden-window e --headless */ };
class VkSwapchainPresenter { /* Vulkan 1.3 VRR + HDR10 ST2084 / scRGB linear + resize seguro */ };
} // namespace ps2::host
```

### 9.3 Matriz de Verificação (Suítes CTest #13 e #14 + Gate `agy-vision` `VIS_*` & `AUD_*`)

| Suíte CTest | Caso de Teste / Gate | Critério Objetivo de Aceite |
| :--- | :--- | :--- |
| **`ps2_host_audio_fmv_qa_tests`** *(Suíte #13 — Parte 5A)* | **1. `Blake3AndHostCliAndBenchHarness`** | Paridade de 100% do BLAKE3 C++20 com vetores oficiais (`""` e bloco multi-chunk `2048 B`), parser CLI `--qa-dump`/`--hdr`/`--widescreen`/`--smooth-motion`/`--bench-vblanks` (incluindo rejeição de erros de sintaxe) e percentis `P50`/`P95`/`P99` + JSON/CSV no `BenchHarness`. |
| **`ps2_host_audio_fmv_qa_tests`** | **2. `AudioSinkLockFreeLimiterFadeAndBackends`** | SPSC lock-free `16384` frames com `0` underruns em fluxo contínuo (e pré-roll silencioso sem falso underrun), fidelidade exata do tap pré-limitador, limitador soft-knee comprimindo `2.5f` para `< 1.0f` com `0` `NaN`/`Inf`, fade cosseno elevado `64` frames (`max |d2| < 0.05f`) e inicialização `Null`/`Auto` (WASAPI/SDL3). |
| **`ps2_host_audio_fmv_qa_tests`** | **3. `PssDemuxerAndMpeg2IpuAvx2VideoAudioDecode`** | Demux de `.PSS` (`0xBA` + `0xE0` + `0xBD` Sony PS-ADPCM) seguido de decodificação MPEG-2 I-frame + P-frame (`MV (+4, +2)` px via Tabela B.10) com IDCT `8x8` AVX2 + CSC BT.601 AVX2 (`PSNR >= 32 dB`) e áudio `48 kHz` Float32 (`RMS > 0.05f`, `0` NaNs). |
| **`ps2_host_audio_fmv_qa_tests`** | **4. `QaDumpAgyVisionEndToEndAudit`** | Emissão de dump estático de 2 frames (`native_1x`, `scene_raw`, `depth`, `scene_postfx`, `ui_plane`, `final` + `audio.wav` Float32 + `reference.wav` + `manifest.json`), validação binária de `RQABUF01` e aprovação com exit `0` / `"passed": true` no `agy-vision.exe check-dump` (`VIS_*` e `AUD_*`). |
| **`ps2_host_swapchain_hdr_tests`** *(Suíte #14 — Parte 5B)* | **1. `FrameGraphOrderHdrAndUiBleedGate`** | Validação do Frame Graph HDR10/scRGB + Smooth Motion ME/Interp em compute shaders SPIR-V com UI compositada estritamente após pós-FX (`VIS_UI_POSTFX_BLEED` + `VIS_TONEMAP_CRUSH` verdes). |
| **`ps2_host_swapchain_hdr_tests`** | **2. `SwapchainPresenterAndHostCliSmoke`** | Inicialização headless / `--hidden-window` do `ps2_next_host`, execução `--qa-dump` + `--bench-vblanks` e aprovação completa no gate `agy-vision`. |

---

## 10. Especificação Técnica Detalhada da Fase 6 — `ps2_port_sdk` Universal

A Fase 6 entrega o kit universal de portabilidade PC em `include/sdk/` e `src/sdk/` (`namespace ps2::sdk`), totalmente desacoplado do legado `PS2Recomp`, sem RmlUi ou ImGui, permitindo conectar hooks em código recompilado, input moderno de teclado/mouse/gamepad, ícones procedurais multi-controle, cursor HD, tradução `.jsonl` com fonte VWF 4x HD e menu nativo de 6 abas sobre os próprios primitivos GS 2D em `<= 80` linhas de callbacks.

### 10.1 Mapa Completo de Arquivos e Orçamentos

| Arquivo(s) | Responsabilidade Principal | Orçamento / Meta |
| :--- | :--- | :--- |
| `include/sdk/hook_registry.hpp`<br>`src/sdk/hook_registry.cpp` | `GuestPtr<T>`, `GuestSpan<T>`, `read_guest_cstring`/`write_guest_cstring`, `MipsAbi` (`$a0..$a3/$t0..$t3`, `$f12..$f19`, `$v0/$f0`, `$sp/$ra`), `HookRegistry` (`PreHookAction::Continue/SkipOriginal`, cadeia pre/post/replace, `add_draw_tag_scope` RAII por frame) e patches binários reversíveis sobre `FlatFnTable` + `FastMemArena`. | `0` overhead em PCs sem hook (ponteiro direto na `FlatFnTable`); `0` alocações na leitura `GuestPtr<T>`. |
| `include/sdk/pc_input_kit.hpp`<br>`src/sdk/pc_input_kit.cpp` | `PcInputKit`: tabela semântica de 64 ações + preset padrão de 20 ações (`StdAction`), rebind dual-slot KBM + Gamepad com resolução de conflitos, guarda `Alt+Enter`, deadzone radial + curva gamma, `CameraRigState` (`FreeOrbit3D`, `FirstPersonHybrid` 90° auto-turn, `HoldRmbLook`), unprojeção de mouse 4:3 pillarbox e síntese `DualShock2PadState` + rampa de 12 pressões direto no `PadManHle`. | `< 5 µs/frame` por janela; sync lock-free com `PadManHle` sem bloqueio EE/IOP. |
| `include/sdk/prompt_icons.hpp`<br>`src/sdk/prompt_icons.cpp` | `PromptIconsKit`: atlas procedural anti-aliased `512x128` RGBA8 (`4` dispositivos × `16` glifos `32x32`: `KeyboardMouse`, `DualSense`, `DualShock2`, `Xbox`), detector de dispositivo ativo com histerese configurável (anti-flicker) e parser de tokens inline `[BTN:Action]`. | Zero assets externos em disco; `0` flicker na troca automática KBM ↔ Controle. |
| `include/sdk/cursor_kit.hpp`<br>`src/sdk/cursor_kit.cpp` | `CursorKit`: faixa procedural `128x32` RGBA8 (`Arrow`, `Hand`, `Crosshair`, `Custom`) + `set_custom_rgba8`, ancoragem exata de hotspot, auto-hide imediato em gamepad ou por inatividade e wake por delta mínimo de mouse. | `< 1 µs/frame` de atualização; upload único na GPU salvo troca de cursor customizado. |
| `include/sdk/l10n_overlay_kit.hpp`<br>`src/sdk/l10n_overlay_kit.cpp` | `L10nOverlayKit`: parser `.jsonl` `GameTranslation` UTF-8 (escapes JSON + pares substitutos UTF-16 `\uXXXX`, indexação `O(1)` por `xxh3_64` de `id` e `source`, hot-reload) + atlas VWF 4x HD `512x256` RGBA8 (`21x8` células `24x32`, baseline `24 px`) com ASCII + diacríticos PT-BR/Latin-1 completos, kerning, word-wrap por largura real em pixels e intercalação de badges `[BTN:*]`. | Lookup `O(1)` por `xxh3_64`; `0` dependências JSON externas; texto PT-BR nítido em 4x HD. |
| `include/sdk/native_menu_kit.hpp`<br>`src/sdk/native_menu_kit.cpp` | `NativeMenuKit`: menu universal de 6 abas (`DISPLAY`, `GRAPHICS`, `AUDIO`, `CONTROLS`, `BINDS`, `SYSTEM`) sobre `NativeOptionsBackend` plugável em `<= 80` linhas, hover/click/drag completo de mouse + navegação teclado/gamepad, modais de captura ao vivo de bind e confirmação de saída, persistência `.ini` e sincronização ao vivo com `HostCliOptions` e `VkFrameGraph`. | Zero RmlUi/ImGui; integração completa em `<= 80` linhas no jogo-alvo. |
| `include/sdk/ps2_port_sdk.hpp`<br>`tests/ps2_port_sdk_tests.cpp` | Header guarda-chuva `ps2_port_sdk.hpp`, `PortSdkSuite`, adaptador `GsPrimitiveUiDrawer` (`UI_2D` sobre `VkGsRenderer` / `PrimitiveAssembler`) e Suíte CTest #15. | `6/6` testes verdes e `15/15` suítes CTest com `0` warnings sob `-Werror`. |

### 10.2 Contratos de Interface C++20 (`namespace ps2::sdk`)

```cpp
namespace ps2::sdk {

template <typename T>
class GuestPtr {
    static_assert(std::is_trivially_copyable_v<T>);
public:
    constexpr explicit GuestPtr(uint32_t guest_addr = 0u) noexcept;
    [[nodiscard]] constexpr uint32_t raw() const noexcept;
    [[nodiscard]] constexpr explicit operator bool() const noexcept;
    [[nodiscard]] T read(const uint8_t* fastmem_base) const noexcept;
    [[nodiscard]] T read(const ps2::ee::EEContext& ctx) const noexcept;
    void write(uint8_t* fastmem_base, const T& value) const noexcept;
    [[nodiscard]] constexpr GuestPtr<T> at(std::ptrdiff_t index) const noexcept;
};

struct MipsAbi {
    static uint32_t arg_u32(const ps2::ee::EEContext& ctx, std::size_t idx) noexcept;
    static int32_t  arg_s32(const ps2::ee::EEContext& ctx, std::size_t idx) noexcept;
    static uint64_t arg_u64(const ps2::ee::EEContext& ctx, std::size_t idx) noexcept;
    template <typename T> static GuestPtr<T> arg_ptr(const ps2::ee::EEContext& ctx, std::size_t idx) noexcept;
    static float    arg_f32(const ps2::ee::EEContext& ctx, std::size_t idx) noexcept;
    static void     set_ret_s32(ps2::ee::EEContext& ctx, int32_t val) noexcept;
    static void     set_ret_f32(ps2::ee::EEContext& ctx, float val) noexcept;
};

enum class PreHookAction : uint8_t { Continue = 0, SkipOriginal = 1 };

class HookRegistry {
public:
    HookId  add_pre_hook(uint32_t guest_pc, std::string_view name, PreHookFn fn);
    HookId  add_post_hook(uint32_t guest_pc, std::string_view name, PostHookFn fn);
    HookId  add_replace_hook(uint32_t guest_pc, std::string_view name, ReplaceHookFn fn);
    HookId  add_draw_tag_scope(uint32_t guest_pc, std::string_view name, ps2::gif::RecompDrawTag tag);
    PatchId patch_u32(uint32_t guest_addr, uint32_t word);
    PatchId patch_mips_nop(uint32_t guest_addr);
    bool    revert_patch(PatchId id);
};

class PcInputKit {
public:
    std::size_t set_binding(ActionId id, BindingSlot slot, InputBinding binding);
    bool        is_action_down(StdAction a) const noexcept;
    static void step_camera_rig(const HostInputFrame& frame, float dt_sec,
                                const CameraRigConfig& cfg, CameraRigState& state) noexcept;
    static bool window_to_virtual_ui(float win_x, float win_y, float win_w, float win_h,
                                     float virtual_w, float virtual_h, bool pillarbox_4_3,
                                     float& out_vx, float& out_vy) noexcept;
    void        push_to_padman(ps2::iop::PadManHle& padman, uint32_t port, uint32_t slot,
                               float dt_sec, const HostInputFrame& frame);
};

class PromptIconsKit { /* atlas 512x128 RGBA8, histerese, parse_inline_tokens("[BTN:...]") */ };
class CursorKit      { /* strip 128x32 RGBA8, custom cursor, gamepad/idle auto-hide, delta wake */ };
class L10nOverlayKit { /* .jsonl UTF-8 + XXH3-64 + atlas VWF 512x256 PT-BR + word-wrap + [BTN:*] */ };

struct NativeOptionsBackend {
    void* user_data = nullptr;
    void (*draw_rect)(void* user, float x, float y, float w, float h, uint32_t rgba8, NativeUiLayer layer) = nullptr;
    void (*draw_text)(void* user, float x, float y, std::string_view utf8_text, float scale, uint32_t rgba8, NativeUiLayer layer) = nullptr;
    void (*draw_uv_quad)(void* user, AtlasKind atlas, float x, float y, float w, float h, float u0, float v0, float u1, float v1, uint32_t rgba8, NativeUiLayer layer) = nullptr;
    void (*play_sfx)(void* user, MenuSfx sfx) = nullptr;
    void (*on_settings_changed)(void* user, const PortSettings& settings) = nullptr;
    void (*on_quit_confirmed)(void* user) = nullptr;
};

class NativeMenuKit { /* 6 abas (Display, Graphics, Audio, Controls, Binds, System) + mouse + INI + sync */ };

} // namespace ps2::sdk
```

### 10.3 Matriz de Verificação (Suíte CTest #15 — `ps2_port_sdk_tests`)

| Caso de Teste | Cobertura & Critério Objetivo de Aceite |
| :--- | :--- |
| **1. `HookRegistryAndGuestPtrFastMemArena`** | Arena real `FastMemArena` 4 GiB + `FlatFnTable`: `GuestPtr<T>`/`GuestSpan<T>`/`read_guest_cstring` através de espelhos `0x00100000`/`0x20100000`/`0x80100000`, `MipsAbi`, hooks encadeados, `PreHookAction::SkipOriginal`, `add_draw_tag_scope` RAII, patches `u32`/`NOP` reversíveis e zero overhead em PCs sem hook. |
| **2. `PcInputKitRebindingCameraAndPadManSynthesis`** | Serialização/parsing + resolução de conflitos de binds, guarda `Alt+Enter`, deadzone radial, `CameraRigState` (`HoldRmbLook` + `FirstPersonHybrid` auto-turn 45°), unprojeção 4:3 pillarbox em `1920x1080` e síntese `DualShock2PadState` + rampa de 12 pressões no `PadManHle`. |
| **3. `PromptIconsAndCursorKitAtlasesAndHysteresis`** | Atlas procedural `512x128` RGBA8 nos 4 dispositivos, detecção com histerese anti-jitter, parser `[BTN:*]`, strip `128x32` RGBA8 de cursores + custom RGBA8 + auto-hide em gamepad/inatividade e wake por delta mínimo. |
| **4. `L10nOverlayKitJsonlAndVwfHdLayout`** | Carga `.jsonl` UTF-8 com escapes/pares substitutos UTF-16 (`\uD83D\uDE00`), lookup `XXH3-64`, hot-reload por timestamp, atlas VWF `512x256` RGBA8 PT-BR, avanço proporcional, kerning, word-wrap e badges `[BTN:*]`. |
| **5. `NativeMenuKit6TabMouseIniAndLiveHostSync`** | Showcase verificado em tempo de compilação (`static_assert <= 80` linhas) plugando 6 abas + mouse click/drag + captura de bind + modal de saída + persistência `.ini` + sync para `HostCliOptions`. |
| **6. `HeadlessVkGsRendererAndFrameGraphUi2dShowcase`** | Renderização headless Vulkan 1.3 (`VkGsRenderer` + `VkFrameGraph` `16:9`) de mundo 3D + menu `NativeMenuKit` + texto PT-BR VWF + cursor em camada `UI_2D` ancorada `4:3` com `0` erros Vulkan Validation. |

---

## 11. Especificação Técnica Detalhada da Fase 7 — Migração Completa do `Busin Project Recomp`

A Fase 7 encerra definitivamente a transição para o `PS2Recomp-Next` autônomo: prepara o runtime unificado de ELFs comerciais (`Ps2VmRuntime`) no núcleo do `PS2Recomp-Next` e remove 100% do submódulo legado `PS2Recomp` (junto com `ImGui`, `RmlUi` e `FFmpeg`) em `Busin Project Recomp`, migrando integralmente **Busin 1 (`SLPM_620.98`)** e **Busin 0 (`SLPM_653.78` v2.01)** para a pilha C++20/AVX2/Vulkan 1.3 com paridade visual/áudio verificada pelo `agy-vision` e orçamentos 6x (4K) no `PerformanceHelper`.

### 11.1 Mapa de Subetapas (7A a 7E), Arquivos e Orçamentos

| Subetapa | Escopo & Entregáveis Principais | Arquivos / Artefatos Alvo | Orçamento / Meta |
| :--- | :--- | :--- | :--- |
| **7A** | **`PS2Recomp-Next` `Ps2VmRuntime` + Remoção 100% do Submódulo Legado `PS2Recomp` + Geração SSA Sem Ghidra:**<br>• Extensões em `EeKernel` (`dispatch_opaque`, DMAC 10 canais `0x10008000..0x1000F590` + `VIF0`/`VIF1`/`GIF`/`IPU` status MMIO + callbacks `DmacStart`/`SifBridge`), `IrxLoader` (FNV-1a 64-bit), `IopSubsystem` + `R3000aMiniJit` (`IopCodeHook` `O(1)` com leitura de GPRs e redirecionamento de PC), `Spu2Avx2` (roteamento 4 barramentos `Master`/`Music`/`Effects`/`Voice`) e `Ps2VmRuntime` + `MpegHleBridge`.<br>• Remoção total de `.gitmodules`, `PS2Recomp`, `ImGui`, `RmlUi` e `FFmpeg` em `Busin Project Recomp`, linkando diretamente ao `PS2Recomp-Next`.<br>• Emissão multi-shard C++20 SSA sem Ghidra via `ps2_next_recomp` para `SLPM_620.98` (`14.438` funcs / `976` JTs) e `SLPM_653.78` v2.01 (`16.981` funcs / `1.726` JTs) com ThinLTO e eliminação definitiva da trava de heap `24,75 MiB` (liberando `25,5 MiB` integrais em Busin 1 e `26,125 MiB = 0x01A20000` em Busin 0 até `0x01FE0000`). | `PS2Recomp-Next`:<br>`include/ee/ee_kernel.hpp`, `src/ee/ee_kernel.cpp`, `include/iop_hle/{irx_loader,r3000a_mini_jit,iop_subsystem,spu2_avx2}.hpp`, `src/iop_hle/*.cpp`, `include/host/ps2_vm_runtime.hpp`, `src/host/ps2_vm_runtime.cpp`, `tests/ps2_vm_runtime_tests.cpp`<br>`Busin Project Recomp`:<br>`CMakeLists.txt`, remoção de `.gitmodules`/`PS2Recomp`, shards `recomp_gen/{busin1,busin0}/` | Emissão SSA `< 2,0 s`/ELF; `16/16` suítes CTest verdes; `0` headers legados; heap livre até `0x01FE0000` (`~31,875 MiB`). |
| **7B** | **Migração de `src/common/*` para `ps2::sdk::PortSdkSuite` + `HdTexManager`:**<br>• Reconstrução fina da camada comum do projeto Busin sobre `Ps2VmRuntime`, `PortSdkSuite` (`HookRegistry`, `PcInputKit`, `PromptIconsKit`, `CursorKit`, `L10nOverlayKit`, `NativeMenuKit`) e `HdTexManager` (`ps2t-v1-xxh3-64` BC7/PNG 4x HD).<br>• Preservação do cursor customizado de adaga alada (`busin_cursor_asset.h` via `CursorKit::set_custom_rgba8`), troca automática de prompts e boot de packs 4x HD (`SLPM-62098` e `SLPM-65378`). | `Busin Project Recomp/src/common/`:<br>`busin_host_main.{h,cpp}`<br>`busin_input.{h,cpp}`<br>`busin_native_options.{h,cpp}`<br>`busin_cursor.{h,cpp}` + `busin_cursor_asset.h`<br>`busin_prompt_icons.{h,cpp}`<br>`busin_hd_boot.{h,cpp}` | `0` RmlUi / `0` ImGui; `< 5 µs/f` de input/UI CPU; upload HD assíncrono sem hitch. |
| **7C** | **Migração Completa de Busin 1 (`SLPM_620.98`, `$gp = 0x005A9AF0`):**<br>• Patch `B1TP` `packdata_toc_patch.bin` (`0x0043AEF0`) sobre `CdvdVfs` Overlay, vídeo progressivo `SMODE2=0`, Widescreen 3D + split da Ordering Table de 32 buckets no bucket `26` (`RecompDrawTag::UI_2D`) e menu gótico nativo no bucket `31` (`0x0016A620`, `0x00108998` `0278.bin`, SFX `0x00106658`).<br>• Microcódigos VU1 `0x0060..0x00F0` executados via `Vu1MicroJit` (e AOT opcional).<br>• Hooks de áudio IOP por hash FNV-1a em `MODHSYN.IRX` (`0x2008b485a891f709`) + `ASDMUS.IRX` (`0x9d5b7cc96ae37569`) + hook EE `0x0040CA68` roteando vozes nos 4 barramentos `Spu2AudioBus`.<br>• Todos os 11 contextos PC de mouse/teclado/câmera 1ª pessoa via `PcInputKit`. | `Busin Project Recomp/src/busin1/*` | Paridade visual/áudio 100%; `0` ghosting em UI `4:3`; `0` stalls de áudio ou `DmaSync`. |
| **7D** | **Migração Completa de Busin 0 (`SLPM_653.78` v2.01, `$gp = 0x00504FF0`):**<br>• Heap integral `0x01A20000` (`0x004931A0`, `0x004932F0`) sem truncamento, progressivo `SMODE2=0` (`0x001002C8`, `0x001008F8`), Widescreen `Cam0`/`Cam1` e split OT `Layer 17/18` (3D) vs `Layer 20` (`UI_2D`) / `Layer 23` (menu nativo `0x00484FD0`, `0x003A2E10` `PACKDATA[2100]`, SFX `0x00494350`).<br>• Kernels `busin0_vu1_aot` (`0x0070..0x0260`) registrados em `Vu1AotRegistry` com fallback automático `Vu1MicroJit`.<br>• Hooks IOP FNV-1a em `MODHSYN.IRX` (`0x1ef1fbc0469ec8b8`) + `MUS.IRX` (`0x022759dd0b60f662`) sobre `Spu2AudioBus`.<br>• FMVs `.PSS` 100% sem FFmpeg via `MpegHleBridge` (`PssDemuxer` + `Mpeg2IpuDecoder` AVX2 `sceIpuRGB32`) e Memory Card virtual compartilhado `mc0/` (`BISLPM-62098`) via `McServHle`. | `Busin Project Recomp/src/busin0/*` | `0` FFmpeg; `>= 85%` HW ROP; `<= 10` RPs/f; save sharing `BISLPM-62098` íntegro. |
| **7E** | **Suítes de Teste, Auditoria `agy-vision` e Benchmarks 6x no `PerformanceHelper`:**<br>• Execução completa de `busin_input_tests`, `busin_qa_dump_tests` e `test_extract_disc.py`.<br>• Captura `--qa-dump` em cenas reais de Busin 1 e Busin 0 (Town e B1F) + validação `agy-vision check-dump` (`VIS_*` e `AUD_*` 100% `passed: true`).<br>• Medição A/B pareada exclusiva no `PerformanceHelper` (`-Sozinho`, CPU/GPU estáveis 30 s, plano `Prisma Jogo`) em escala 6x (4K). | `Busin Project Recomp/tests/*`, dumps QA + relatórios `PerformanceHelper` | Busin 1 6x (4K): **`< 3,0 ms/f`**;<br>Busin 0 Town/B1F 6x (4K): **`< 5,0 ms/f`**;<br>`VIS_*`/`AUD_*` 100% verdes. |

### 11.2 Contratos de Integração C++20 (`Ps2VmRuntime`, `IopCodeHook`, `Spu2AudioBus` & `PortSdkSuite`)

```cpp
// 1. Extensões EE Kernel (include/ee/ee_kernel.hpp)
namespace ps2::ee {
struct DmacStartCallbacks {
    void* user = nullptr;
    bool (*on_channel_start)(void* user, EeKernel& kernel, DmaChannelId ch, DmaChannelRegs& regs) = nullptr;
};
struct SifBridgeCallbacks {
    void*    user = nullptr;
    int32_t  (*on_sif_set_dma)(void* user, EeKernel& kernel, EEContext& ctx, uint32_t sdd_addr, uint32_t count, bool from_irq) = nullptr;
    int32_t  (*on_sif_set_reg)(void* user, uint32_t reg, uint32_t val) = nullptr;
    uint32_t (*on_sif_get_reg)(void* user, uint32_t reg) = nullptr;
};
// EeKernel: set_dispatch_opaque(void*), set_dmac_start_callbacks(...), set_sif_bridge_callbacks(...),
//           dmac_channel(DmaChannelId), alloc_heap_bytes(bytes, align), MMIO 10 canais + VIF/GIF/IPU/SBUS.
} // namespace ps2::ee

// 2. Hooks IOP FNV-1a & Roteamento SPU2 4 Barramentos (include/iop_hle/)
namespace ps2::iop {
struct IopCodeHookContext {
    IopSubsystem* iop         = nullptr;
    uint32_t*     gpr         = nullptr; // 32 GPRs do R3000aState ativo
    uint32_t      pc          = 0u;      // mutável: alterar redireciona o PC imediatamente
    uint32_t      module_base = 0u;
    uint64_t      module_hash = 0u;      // FNV-1a 64-bit dos bytes crus do .IRX
};
using IopCodeHookFn = std::function<void(IopCodeHookContext&)>;

enum class Spu2AudioBus : uint8_t { Master = 0, Music = 1, Effects = 2, Voice = 3, Count = 4 };
// IopSubsystem: add_code_hook(module_fnv1a_hash, offset, fn), clear_code_hooks(),
//               set_voice_bus(core, voice, bus), set_input_bus(core, bus), set_bus_gain(bus, gain), bus_samples(bus).
} // namespace ps2::iop

// 3. Runtime Unificado de ELF Comercial & Ponte MPEG Zero-FFmpeg (include/host/ps2_vm_runtime.hpp)
namespace ps2::host {
class MpegHleBridge {
public:
    bool load_pss_memory(const uint8_t* data, std::size_t size, std::string& out_error);
    void push_bs(const uint8_t* es_bytes, std::size_t len);
    bool decode_rgb32_macroblocks(uint8_t* ee_rdram, std::size_t rdram_size, uint32_t guest_dst_addr,
                                  uint32_t max_bytes, uint32_t& out_w, uint32_t& out_h, uint32_t& out_mb_count);
    std::size_t pull_audio_f32(float* out_lr, std::size_t max_frames) noexcept;
};

class Ps2VmRuntime {
public:
    static constexpr uint32_t kUiVirtualFbp = 0x8000u; // Plano UI_2D transparente isolado (>= 0x4000u, fora dos 4 MiB de VRAM GS)
    [[nodiscard]] bool        init(const VmBootConfig& cfg);
    void                      shutdown() noexcept;
    [[nodiscard]] ElfLoadInfo load_elf_memory(const uint8_t* elf_bytes, std::size_t elf_size);
    [[nodiscard]] ElfLoadInfo load_elf_file(const std::filesystem::path& elf_path);
    [[nodiscard]] VmFrameStats step_frame(uint64_t ee_cycles = ps2::ee::kVblankPeriodEeCycles, bool run_present = true);
    [[nodiscard]] bool        capture_qa_dump(const QaDumpConfig& qcfg, uint32_t num_frames, std::string& out_error);
    [[nodiscard]] static Ps2VmRuntime* from_runtime_opaque(void* runtime_opaque) noexcept;
    // Acesso direto: arena(), fn_table(), kernel(), iop(), hooks(), mpeg(), gs_renderer(), frame_graph(), audio_sink().
};
} // namespace ps2::host
```

### 11.3 Matriz de Verificação (Suíte CTest #16 `ps2_vm_runtime_tests` + Gates `Busin Project Recomp`)

| Suíte / Gate | Caso de Teste / Critério | Meta Objetiva de Aceite |
| :--- | :--- | :--- |
| **`ps2_vm_runtime_tests`** *(Suíte CTest #16 — Prep Fase 7)* | **1. `EeKernelDispatchOpaqueDmac10ChAndSifBridge`** | `dispatch_opaque()` entregue em threads, INTC, DMAC, alarms e `SetSyscall`; 10 canais DMAC (`0x10008000..0x1000D480`) + globais `D_CTRL`/`D_STAT`/`D_ENABLER=0x1201` + `VIF`/`GIF`/`IPU` status `0`; `DmacStartCallbacks` e `SifBridgeCallbacks`; heap livre `>= 26,125 MiB` (`0x01A20000`) sem trava `24,75 MiB`. |
| **`ps2_vm_runtime_tests`** | **2. `IrxFnv1aHashIopCodeHooksAndSpu2AudioBuses`** | Hash FNV-1a 64-bit exato em `LoadedIrxModule`, disparo determinístico de `add_code_hook` em `ForceInterpreter` e `TieredX64` (leitura/escrita GPR + redirecionamento `ctx.pc`), roteamento 4 barramentos `Spu2AudioBus` (`Master`/`Music`/`Effects`/`Voice`) com mute seletivo e `bus_samples()` + roundtrip `PS2S` v1.1. |
| **`ps2_vm_runtime_tests`** | **3. `Ps2VmRuntimeElfLoaderVfsOverlayAndSifRpcEndToEnd`** | Carga `PT_LOAD` + BSS + `$gp` + root thread em `FastMemArena`, montagem standalone de pasta extraída via `CdvdVfs` Overlay, handshake Sony `SIFCmd`/`SIFRPC` real (`INIT`/`BIND`/`CALL`/`REND` via DMAC CH5 `SIF0` + `SIF_SID_LOADFILE` carregando `.IRX` customizado + `Cdvd`/`PadMan`/`McServ`/`LibSd`). |
| **`ps2_vm_runtime_tests`** | **4. `Ps2VmRuntimeGraphicsPipelineVif1Vu1GifAndUi2dIsolation`** | Pipeline completo DMAC CH1 `VIF1` (`MPG`/`UNPACK`/`MSCAL` -> `Vu1MicroJit` -> `XGKICK` PATH 1 + `DIRECT` PATH 2) + DMAC CH2 `GIF` PATH 3 (`PACKED`/`REGLIST`/`IMAGE` upload VRAM) -> `VkGsRenderer` (plano `UI_2D` transparente `kUiVirtualFbp` isolado sob `HookRegistry::add_draw_tag_scope`) -> `VkFrameGraph` `16:9` com `0` erros Vulkan Validation. |
| **`ps2_vm_runtime_tests`** | **5. `Ps2VmRuntimeMpegHleBridgeZeroFfmpegAndQaDump`** | Demux `.PSS` + decodificação MPEG-2 AVX2 em macroblocos `16x16` RGBA32 (`sceIpuRGB32`) gravados direto na RDRAM EE + áudio `48 kHz` Float32 (`0` NaNs) + captura `--qa-dump` (`RQABUF01` + WAV + `manifest.json`) com `0` erros Vulkan Validation. |
| **Gates `Busin Project Recomp`** *(Subetapas 7B–7E)* | **`busin_input_tests`, `busin_qa_dump_tests`, `test_extract_disc.py`, `agy-vision`, `PerformanceHelper` 6x** | Remoção 100% de `PS2Recomp`/`ImGui`/`RmlUi`/`FFmpeg`; `agy-vision check-dump` (`VIS_*` e `AUD_*`) `passed: true` em Busin 1 e Busin 0; frametime P50 em 6x (4K) **`< 3,0 ms/f`** (Busin 1) e **`< 5,0 ms/f`** (Busin 0 Town/B1F). |

---

## 12. Especificação Técnica Detalhada da Fase 8 — Pipeline Universal Next-Gen Post-FX & Otimização 10x

A Fase 8 introduz no nível do framework `PS2Recomp-Next` um pipeline de pós-processamento moderno, universal e desativável por jogo (executado estritamente sobre o buffer de cena **antes** de `ui_compose`), aliado a uma otimização de largura de banda de **10x** no `VkFrameGraph` para gameplay e benchmarks em 4K (6x).

### 12.1 Exportação de Depth Hardware (`VK_FORMAT_D32_SFLOAT`) e Reconstrução de Normais View-Space
- **Zero Passe Extra de Geometria:** o `VkGsRenderer` exporta diretamente o depth buffer hardware de **32 bits (`VK_FORMAT_D32_SFLOAT`)** via `prepare_present_frame_ex` a partir do passe nativo de cena (cobrindo tanto Fast-Path HW ROP quanto ROV Interlock), sem re-submeter primitivos da cena.
- **Latch Automático Normal-Z vs. Reversed-Z:** inspeção contínua da convenção de profundidade do jogo-alvo (`Z` crescente vs. decrescente, `near`/`far` e faixa efetiva do framebuffer) com latch automático para normalizar a profundidade em `[0, 1]` antes dos passes de tela.
- **Reconstrução de Normais View-Space 3-Tap Segura a Descontinuidades:** o estágio inicial de pós-processamento (`gs_postfx_gtao_ssgi.comp`) reconstrói normais a partir do gradiente de profundidade escolhendo, por eixo (`X`/`Y`), a diferença finita (esquerda/direita, cima/baixo) de menor salto de profundidade para eliminar halos e silhuetas quebradas em bordas de geometria.

### 12.2 Perfil Universal `PostFxConfig` & `PostFxPreset` (`include/host/postfx_profile.hpp`)
- **Configuração por Jogo e Ajuste Fino:** define `PostFxConfig` e `PostFxPreset` em `include/host/postfx_profile.hpp` com os presets oficiais:
  - `Off`: bypass completo do pipeline Next-Gen (somente caminho fiel/clássico).
  - `AuthenticPlus`: realce sutil preservando direção de arte original do PS2.
  - `DungeonAtmospheric`: contraste, névoa volumétrica e oclusão calibrados para ambientes fechados (ex.: *Busin 1* / *Busin 0*).
  - `OutdoorCinematic`: alcance dinâmico, bloom HDR, shafts e sombras suaves voltados a cenários abertos.
  - `UltraNextGen`: qualidade máxima com todos os estágios ativos.
  - `Custom`: parâmetros individuais controláveis por título.
- **Integração Ponta a Ponta:** propagação direta de `PostFxConfig` entre `VkFrameGraph`, `Ps2VmRuntime` e `ps2_port_sdk` (`NativeMenuKit` + persistência em `.ini`), permitindo calibragem caso a caso por jogo sem recompilar shaders ou núcleo.

### 12.3 Efeitos Scene-Only SOTA (Estritamente Pré-`ui_compose`)
- **Invariante de Isolamento UI/2D:** todo o pipeline executa sobre `scene_raw` **antes** da composição de `ui_plane` (`ui_compose`), garantindo **zero vazamento em HUD, retratos e texto**. Em telas 2D planas (menus full-screen, telas de título) e FMVs `.PSS`, a variação de profundidade detectada atenua automaticamente os efeitos 3D dependentes de depth/normal.
- **Estágios Implementados:**
  1. **GTAO (Ground-Truth Ambient Occlusion):** multi-slice horizon search no espaço de tela com **Jimenez multi-bounce albedo**, evitando escurecimento artificial em superfícies claras e cantos.
  2. **SSGI & 1-Bounce Indirect Light:** raymarching screen-space de luz indireta de 1 rebote com **denoiser bilateral conjunto compensado por movimento** (guiado por profundidade, normal e vetores de movimento).
  3. **PCSS (Percentage-Closer Soft Shadows):** sombras suaves screen-space com endurecimento por contato (*blocker search* seguido de *PCF Vogel-disk* com penumbra variável).
  4. **Volumetric Fog:** raymarching volumétrico com extinção **Beer-Lambert**, função de fase anisotrópica **Henyey-Greenstein** e modulação de *light shafts* por sombra.
  5. **HDR Bloom:** pirâmide **5-Mip Karis 13-tap downsample** (supressão de fireflies) + **9-tap tent upsample** em espaço linear HDR.
  6. **DLAA + Acumulação Temporal + RCAS:** anti-aliasing **Andreev short/long-edge DLAA** em resolução nativa, acumulação temporal compensada por movimento com **variance clipping em espaço YCoCg** e nitidez adaptativa **RCAS**.

### 12.4 Otimização 10x de Largura de Banda no `VkFrameGraph` (`output_flags`)
- **Problema:** gravar simultaneamente todos os storage images intermediários de QA (`native_1x`, `scene_raw`, `depth`, `scene_postfx`, `ui_plane`, SDR + HDR) durante gameplay normal ou benchmarks 4K satura a largura de banda de escrita da GPU.
- **Solução:** introdução da máscara **`output_flags`** no `VkFrameGraph` para fazer *gating* lazy explícito de todas as escritas exclusivas de QA e desabilitar saídas SDR/HDR inativas fora de `--qa-dump`.
- **Resultado Medido:** redução de **~85%** na largura de banda de escrita em storage images em 4K (6x) durante gameplay e benchmarks sem alterar a saída visual apresentada na swapchain.

### 12.5 Matriz de Verificação da Fase 8 *(Sign-Off 17/17 CTest)*
| Critério / Gate | Resultado Verificado |
| :--- | :--- |
| **Profundidade & Normais (`VK_FORMAT_D32_SFLOAT`)** | Export `VK_FORMAT_D32_SFLOAT` direto via `prepare_present_frame_ex` (zero passe extra), latch automático Normal-Z / Reversed-Z validado e zero halo em bordas na reconstrução 3-tap. |
| **Shaders SPIR-V & `NativeMenuKit` / `.ini`** | 5 compute shaders SPIR-V Vulkan 1.3 (`gs_postfx_gtao_ssgi.comp`, `gs_postfx_fog_pcss.comp`, `gs_postfx_bloom_down.comp`, `gs_postfx_bloom_up.comp`, `gs_postfx_dlaa_compose.comp`), linhas roláveis Graphics no `NativeMenuKit` e persistência `[PostFX]` em `.ini` sem stutter nem recriação de swapchain. |
| **Suíte CTest #17 (`ps2_nextgen_postfx_tests`)** | **17/17 suítes CTest verdes (`23,83s`, `0` warnings `-Werror`, `0` erros Vulkan Validation)**. |
| **QA Visual Comercial 6x (`agy-vision`)** | `passed: true` (`failed_rules: []`, zero bleed de UI) em 6x (`4096x2688`, `16:9`, `scRGB`) em **Busin 1** e **Busin 0**. |
| **Largura de Banda 4K (`output_flags`) & Frametimes 300 VBlanks** | Redução de ~85% na banda de escrita de storage images em 4K; **Busin 1:** `~3,06 ms/frame` P50 (`2,48 ms` min); **Busin 0:** `3,51–3,82 ms/frame` P50 (`100%` HW ROP). |

---

## 13. Fase 10 — `Busin Project Recomp` em Produção Completa *(Concluída)*

A Fase 10 consolidou o projeto piloto comercial **`Busin Project Recomp`** (*Wizardry: Tale of the Forsaken Land* `SLPM_620.98` e *Busin 0: Wizardry Alternative Neo* `SLPM_653.78` v2.01) utilizando integralmente todas as capacidades entregues nas Fases 1–9 do `PS2Recomp-Next`:
- **Pipeline Visual & VRR Completo:** `VkGsRenderer` (HW ROP Dual-Source + Early-Z + isolamento `UI_2D`), `VkFrameGraph` 4K/6x `16:9` `scRGB`, Smooth Motion sub-frame `120–240 Hz` + `SplitRateCameraInterpolator` e pipeline Next-Gen Post-FX completo (GTAO/SSGI/PCSS/Volumetric Fog/SSR/Auto-Exposure/Bloom/DLAA) controlável em tempo real pelo menu nativo.
- **Áudio Hi-Fi & Assets 4x HD:** `Spu2Avx2` em modo `HiFiPolyphaseSinc` com crossfeed binaural de fone, `HdTexManager` v2 com pacotes BC7 mipmapped e companheiros PBR `_n`/`_orm`, além de FMVs `.PSS` nativos sem FFmpeg.
- **Selo de Produção:** zero resíduos do `PS2Recomp` legado, `ImGui`, `RmlUi` ou `FFmpeg`; suítes automatizadas e auditorias visuais `agy-vision` 100% aprovadas.

---

## 14. Fase 11 — Expansão do Portfólio PS2 & Endurecimento Upstream *(Concluída)*

A Fase 11 validou a universalidade do `PS2Recomp-Next` além da franquia *Busin* em três novos títulos comerciais de arquiteturas, toolchains e gêneros distintos — **Hungry Ghosts (`SCPS-15046`)**, **Kowloon Youma Gakuenki re:charge** e **Fuuun Bakumatsuden** — convertendo os achados de campo em endurecimentos definitivos no núcleo upstream (**Fase 11D**):

### 14.1 Endurecimentos Upstream Integrados na Fase 11D
1. **Suporte Nativo a `PT_LOAD` nos 16 KiB de EE Scratchpad (`src/recomp/elf_analyzer.cpp`, `src/host/ps2_vm_runtime.cpp`):**
   - ELFs comerciais compilados com Metrowerks CodeWarrior (ex.: *Hungry Ghosts* `SCPS-15046`) emitem program headers `PT_LOAD` apontando diretamente para a janela virtual de 16 KiB do EE Scratchpad (`0x70000000..0x70003FFF` e alias KSEG3 `0xF0000000..0xF0003FFF`).
   - `ElfImage::load_from_bytes` valida o endereço virtual bruto antes da máscara de 29 bits, aceita segmentos integralmente contidos nos 16 KiB de Scratchpad sem expandir `image_bytes_` nem `loaded_min_vaddr_`/`loaded_max_vaddr_`, e continua rejeitando qualquer estouro (`> 16 KiB`, `p_filesz > p_memsz` ou payload truncado).
   - `Ps2VmRuntime::load_elf_memory` valida `ph.p_vaddr` antes da máscara de RDRAM, copia `p_filesz` para `arena_.scratchpad_ptr() + offset` e zera `p_memsz - p_filesz` no Scratchpad sem jamais sobrescrever `RDRAM[0..16384)` nem alterar os limites de heap `min_vaddr`/`max_end`.
2. **Shards C++20 SSA Limpos Out-of-the-Box sob `-Werror` / `/WX` (`src/recomp/ssa_lifter_emitter.cpp`):**
   - Cada `recomp_shard_NNN.cpp` gerado pelo `SsaLifterEmitter` passa a emitir um bloco portável de pragmas de diagnóstico (`#pragma GCC diagnostic push/ignored` para `-Wunused-label`, `-Wunused-variable`, `-Wunused-parameter`, `-Wconversion` e `-Wself-assign` sob `__clang__`; `#pragma warning(push/disable : 4100 4101 4102)` no MSVC, com `pop` simétrico ao fim do shard), permitindo compilar shards comerciais de 8.000–18.000 funções sob `-Werror`/`/WX` sem gambiarras de flags por jogo no `CMakeLists.txt`.
3. **Ordem Canônica PS2 GS RGBA8 no `NativeMenuKit` (`src/sdk/native_menu_kit.cpp`, `tests/ps2_port_sdk_tests.cpp`):**
   - Introdução do helper `constexpr pack_rgba(r, g, b, a)` em `NativeMenuKit::render`, convertendo todas as cores de fundo, painel, abas, linhas, sliders, steppers, barra de rolagem e modais de `0xAARRGGBB` para a ordem canônica PS2 GS RGBA8 (`R` em `[0..7]`, `G` em `[8..15]`, `B` em `[16..23]`, `A` em `[24..31]`), alinhada ao `GsPrimitiveUiDrawer`.

### 14.2 Matriz de Sign-Off da Fase 11D
| Gate de Verificação | Critério & Resultado |
| :--- | :--- |
| **Regressão EE Scratchpad `PT_LOAD` (`ps2_vm_runtime_tests` Test 10)** | Valida BSS-only `16 KiB`, payload inicializado + BSS, alias KSEG3 `0xF0001000`, isolamento intacto de `RDRAM[0..16384)` e bounds de heap, além da rejeição determinística de Scratchpad `20 KiB`, overflow parcial (`0x70003F00`) e payload truncado. |
| **Compilação Estrita de Shards SSA (`ps2_r5900_vu0_lifter_tests`)** | Shards compilados diretamente com `clang++ -Wall -Wextra -Wconversion -Werror` sem `-Wno-unused-label` externo, validando presença dos pragmas portáveis Clang/GCC/MSVC no arquivo gerado. |
| **Cores Canônicas RGBA8 (`ps2_port_sdk_tests` Test 5)** | Confirma canal azul dominante (`B > R`) em aba ativa, preenchimento de slider, barra de rolagem, painel e backdrop, e canal vermelho dominante (`R > B`) no botão `Confirm` do modal de saída. |
| **Build, `19/19` CTest & QA Visual (`ps2_next_host`)** | **19/19 suítes CTest verdes (`0` warnings `-Werror`, `0` erros Vulkan Validation)** + captura headless `ps2_next_host --upscale 4 --widescreen 16:9 --hdr scrgb --postfx ultra --qa-frames 2` aprovada em `av_check_dump` e `av_verify_visual`. |
