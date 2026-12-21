# PS2Recomp-Next

Multi-core **C++20 / AVX2** runtime, **VU1 AOT** microprogram compiler, and **Vulkan 1.3** Graphics Synthesizer renderer for PlayStation 2 static recompilation projects (`ps2_recomp_engine`).

Separated from [PS2Recomp](https://github.com/maliquem/PS2Recomp) into a standalone repository so multiple PS2 recompilation projects can consume `ps2_recomp_core` independently.

## Architecture Overview

- **EE & DMAC (`include/ee/`, `src/ee/`)**: Emotion Engine context and DMA chain walker (`DmaTagId`, TTE, MFIFO wrap, synchronous Scratchpad `0x70000000` snapshots).
- **Lock-Free Runtime (`include/common/`)**: 64-byte cache-line-aligned `SpscRingQueue`, triple-buffered frame arenas, non-IEEE 754 PS2 AVX2/SSE4.1 math helpers (`FTOI0/4/12/15`, finite clamping), and `xxhash64`.
- **VIF1 & VU1 AOT (`include/vif_vu1/`, `src/vif_vu1/`, `tools/vu1_aot_compiler/`)**: AVX2 `VIF1` unpacker, `XGKICK` parser with pre-`FTOI4` Shadow Float preservation, VU1 AOT dispatch registry, and static VU1 microcode lifter/emitter (`vu1_aot_compiler` + `mpg_extractor.py`).
- **GIF Arbitrator (`include/gif/`, `src/gif/`)**: Priority arbitration across `PATH 1`, `PATH 2`, and `PATH 3` (`MSKPATH3`) with semantic tagging.
- **IOP HLE (`include/iop_hle/`, `src/iop_hle/`)**: Asynchronous IOP service and SPU2 SIMD mixer interface.
- **Vulkan 1.3 GS Renderer (`include/gs_vk/`, `src/gs_vk/`)**: 4 MiB VRAM tracked at page (8 KiB) and block (256 B) granularity, bindless texture/CLUT table (`VK_EXT_descriptor_indexing`), Command Tape with lossless tile pruning, Fast-Path hardware ROP (`gs_fast.frag` / `gs_fast_earlyz.frag` + dual-source blend), and ordered programmable blending via `VK_EXT_fragment_shader_interlock` (`gs_interlock_rov.frag`).

For full design invariants and pipeline details, see [PS2_Recomp_Multicore_Vulkan_Agent_Spec.md](PS2_Recomp_Multicore_Vulkan_Agent_Spec.md).

## Repository Layout

- `CMakeLists.txt` — Builds `ps2_recomp_core`, `ps2_gs_shaders` (SPIR-V), `vu1_aot_compiler`, and standalone CTest suites
- `include/` — Public C++20 headers (`common/`, `ee/`, `vif_vu1/`, `gif/`, `iop_hle/`, `gs_vk/`)
- `src/` — Core implementation and Vulkan GLSL shaders (`src/gs_vk/shaders/`)
- `tools/vu1_aot_compiler/` — VU1 microcode extractor (`mpg_extractor.py`), CFG lifter, cycle simulator, and C++20 emitter (`vu1_aot_compiler`)
- `tests/` — Zero-dependency unit and headless Vulkan integration test suites

## Building & Testing

Requires a C++20 compiler, CMake >= 3.22, and the Vulkan 1.3 SDK (with `glslc` or `glslangValidator` when `PS2_ENABLE_VULKAN=ON`).

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

### Key CMake Options

| Option | Default | Description |
|---|---:|---|
| `PS2_WARNINGS_AS_ERRORS` | `ON` | Treat compiler warnings as errors (`-Werror` / `/WX`) |
| `PS2_ENABLE_AVX2` | `ON` | Enable AVX2 + FMA + SSE4.1 on x86_64 |
| `PS2_ENABLE_VULKAN` | `ON` | Enable Vulkan 1.3 backend and SPIR-V shader compilation |
| `PS2_REQUIRE_VULKAN` | `OFF` | Fail CMake configure if Vulkan SDK / `glslc` is missing |
| `PS2_BUILD_TOOLS` | `ON` (top-level) | Build `vu1_aot_compiler` CLI |
| `PS2_BUILD_TESTS` | `ON` (top-level) | Register unit & headless Vulkan tests in CTest |
| `PS2_USE_GTEST` | `OFF` | Use external `GTest::gtest_main` instead of the built-in runner |
