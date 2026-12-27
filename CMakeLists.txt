cmake_minimum_required(VERSION 3.22)

project(ps2_recomp_engine
    VERSION 0.1.0
    DESCRIPTION "Multi-Core C++20/AVX2 Runtime, VU1 AOT & Vulkan 1.3 Renderer for PS2 Static Recompilation"
    LANGUAGES CXX
)

# ============================================================================
# 1. OPÇÕES GLOBAIS DO PROJETO (OTIMIZADAS PARA EXECUÇÃO INCREMENTAL POR AGENTES)
# ============================================================================
option(PS2_WARNINGS_AS_ERRORS "Trata warnings de compilação como erros (-Werror / /WX)" ON)
option(PS2_ENABLE_AVX2        "Ativa instruções SIMD AVX2 + FMA + SSE4.1 em x86_64" ON)
option(PS2_ENABLE_VULKAN      "Habilita backend Vulkan 1.3 e compilação automática SPIR-V" ON)
option(PS2_REQUIRE_VULKAN     "Falha a configuração caso Vulkan SDK/glslc não estejam instalados" OFF)
option(PS2_USE_GTEST          "Usa GoogleTest externo (GTest::gtest_main) em vez do runner standalone embutido" OFF)
option(PS2_ENABLE_ASAN_UBSAN  "Ativa AddressSanitizer + UndefinedBehaviorSanitizer em GCC/Clang" OFF)
option(PS2_BUILD_TOOLS        "Compila ferramentas CLI (vu1_aot_compiler)" ${PROJECT_IS_TOP_LEVEL})
option(PS2_BUILD_TESTS        "Registra suítes de testes unitários no CTest" ${PROJECT_IS_TOP_LEVEL})

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON) # Gera compile_commands.json automaticamente para análise estática do Neon

find_package(Threads REQUIRED)
find_package(Python3 COMPONENTS Interpreter QUIET)

# ============================================================================
# 2. TARGET DE CONFIGURAÇÃO COMPARTILHADA (C++20 + AVX2/FMA MULTIPLATAFORMA)
# ============================================================================
add_library(ps2_compiler_flags INTERFACE)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "(x86_64|AMD64|amd64|i686|x86)")
    set(_PS2_IS_X86 TRUE)
else()
    set(_PS2_IS_X86 FALSE)
    if(PS2_ENABLE_AVX2)
        message(WARNING "[PS2Recomp] Arquitetura '${CMAKE_SYSTEM_PROCESSOR}' não é x86_64; flags nativas AVX2 foram ignoradas.")
    endif()
endif()

if(MSVC)
    # Distingue cl.exe puro de clang-cl.exe no Windows
    target_compile_options(ps2_compiler_flags INTERFACE
        /W4
        /permissive-
        /Zc:__cplusplus
        /EHsc
    )
    if(PS2_WARNINGS_AS_ERRORS)
        target_compile_options(ps2_compiler_flags INTERFACE /WX)
    endif()

    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        target_compile_options(ps2_compiler_flags INTERFACE -Wno-unknown-attributes)
        if(PS2_ENABLE_AVX2 AND _PS2_IS_X86)
            target_compile_options(ps2_compiler_flags INTERFACE /arch:AVX2 -mfma -msse4.1)
        endif()
    else()
        # Ignora atributos [[gnu::always_inline]] desconhecidos pelo cl.exe puro
        target_compile_options(ps2_compiler_flags INTERFACE /wd5030)
        if(PS2_ENABLE_AVX2 AND _PS2_IS_X86)
            target_compile_options(ps2_compiler_flags INTERFACE /arch:AVX2)
        endif()
    endif()

    target_compile_definitions(ps2_compiler_flags INTERFACE
        NOMINMAX
        WIN32_LEAN_AND_MEAN
        _CRT_SECURE_NO_WARNINGS
    )
else()
    # GCC / Clang / MinGW
    target_compile_options(ps2_compiler_flags INTERFACE
        -Wall
        -Wextra
        -Wshadow
        -Wconversion
        -Wno-sign-conversion
    )
    if(PS2_WARNINGS_AS_ERRORS)
        target_compile_options(ps2_compiler_flags INTERFACE -Werror)
    endif()
    if(PS2_ENABLE_AVX2 AND _PS2_IS_X86)
        target_compile_options(ps2_compiler_flags INTERFACE -mavx2 -mfma -msse4.1)
    endif()
    if(PS2_ENABLE_ASAN_UBSAN)
        target_compile_options(ps2_compiler_flags INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(ps2_compiler_flags INTERFACE -fsanitize=address,undefined)
    endif()
endif()

# ============================================================================
# 3. DESCOBERTA DO VULKAN 1.3 & PIPELINE AUTOMÁTICO DE COMPILAÇÃO SPIR-V
# ============================================================================
set(_PS2_VULKAN_AVAILABLE FALSE)
set(_PS2_SPIRV_COMPILER "")
set(_PS2_SPIRV_COMPILER_DISPLAY "None")
set(_PS2_SPIRV_COMPILER_KIND "")

if(PS2_ENABLE_VULKAN)
    if(PS2_REQUIRE_VULKAN)
        find_package(Vulkan REQUIRED)
    else()
        find_package(Vulkan QUIET)
    endif()

    if(Vulkan_FOUND)
        set(_PS2_VULKAN_AVAILABLE TRUE)
    endif()

    # Prefere glslc (Shaderc do Vulkan SDK), com fallback automático para glslangValidator
    if(TARGET Vulkan::glslc)
        set(_PS2_SPIRV_COMPILER "$<TARGET_FILE:Vulkan::glslc>")
        set(_PS2_SPIRV_COMPILER_DISPLAY "Vulkan::glslc")
        set(_PS2_SPIRV_COMPILER_KIND "GLSLC")
    else()
        find_program(PS2_GLSLC_EXECUTABLE NAMES glslc HINTS "$ENV{VULKAN_SDK}/bin" "$ENV{VULKAN_SDK}/Bin")
        if(PS2_GLSLC_EXECUTABLE)
            set(_PS2_SPIRV_COMPILER "${PS2_GLSLC_EXECUTABLE}")
            set(_PS2_SPIRV_COMPILER_DISPLAY "${PS2_GLSLC_EXECUTABLE}")
            set(_PS2_SPIRV_COMPILER_KIND "GLSLC")
        else()
            find_program(PS2_GLSLANG_EXECUTABLE NAMES glslangValidator HINTS "$ENV{VULKAN_SDK}/bin" "$ENV{VULKAN_SDK}/Bin")
            if(PS2_GLSLANG_EXECUTABLE)
                set(_PS2_SPIRV_COMPILER "${PS2_GLSLANG_EXECUTABLE}")
                set(_PS2_SPIRV_COMPILER_DISPLAY "${PS2_GLSLANG_EXECUTABLE}")
                set(_PS2_SPIRV_COMPILER_KIND "GLSLANG")
            endif()
        endif()
    endif()

    if(PS2_REQUIRE_VULKAN AND NOT _PS2_SPIRV_COMPILER)
        message(FATAL_ERROR "[PS2Recomp] PS2_REQUIRE_VULKAN=ON, mas nem 'glslc' nem 'glslangValidator' foram encontrados.")
    endif()
endif()

set(PS2_SHADER_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders")
set(PS2_CANONICAL_SHADERS
    "src/gs_vk/shaders/gs_swizzle_upload.comp"
    "src/gs_vk/shaders/gs_unswizzle_clut.comp"
    "src/gs_vk/shaders/gs_uber.vert"
    "src/gs_vk/shaders/gs_fast.frag"
    "src/gs_vk/shaders/gs_fast_earlyz.frag"
    "src/gs_vk/shaders/gs_interlock_rov.frag"
    "src/gs_vk/shaders/gs_z_d32_to_r32.comp"
    "src/gs_vk/shaders/gs_z_r32_to_d32.vert"
    "src/gs_vk/shaders/gs_z_r32_to_d32.frag"
    "src/gs_vk/shaders/gs_smooth_motion_me.comp"
    "src/gs_vk/shaders/gs_smooth_motion_interp.comp"
    "src/gs_vk/shaders/gs_postfx_gtao_ssgi.comp"
    "src/gs_vk/shaders/gs_postfx_fog_pcss.comp"
    "src/gs_vk/shaders/gs_postfx_ssr.comp"
    "src/gs_vk/shaders/gs_postfx_auto_exposure.comp"
    "src/gs_vk/shaders/gs_postfx_bloom_down.comp"
    "src/gs_vk/shaders/gs_postfx_bloom_up.comp"
    "src/gs_vk/shaders/gs_postfx_dlaa_compose.comp"
)

set(_PS2_COMPILED_SPV_FILES "")
foreach(_shader_rel IN LISTS PS2_CANONICAL_SHADERS)
    set(_shader_abs "${CMAKE_CURRENT_SOURCE_DIR}/${_shader_rel}")
    if(EXISTS "${_shader_abs}" AND NOT _PS2_SPIRV_COMPILER STREQUAL "")
        get_filename_component(_shader_name "${_shader_rel}" NAME)
        set(_spv_out "${PS2_SHADER_OUTPUT_DIR}/${_shader_name}.spv")

        if(_PS2_SPIRV_COMPILER_KIND STREQUAL "GLSLC")
            add_custom_command(
                OUTPUT "${_spv_out}"
                COMMAND "${CMAKE_COMMAND}" -E make_directory "${PS2_SHADER_OUTPUT_DIR}"
                COMMAND "${_PS2_SPIRV_COMPILER}" --target-env=vulkan1.3 -O "${_shader_abs}" -o "${_spv_out}"
                DEPENDS "${_shader_abs}"
                COMMENT "[SPIR-V glslc] Compilando ${_shader_rel} -> ${_shader_name}.spv"
                VERBATIM
            )
        else()
            add_custom_command(
                OUTPUT "${_spv_out}"
                COMMAND "${CMAKE_COMMAND}" -E make_directory "${PS2_SHADER_OUTPUT_DIR}"
                COMMAND "${_PS2_SPIRV_COMPILER}" -V --target-env vulkan1.3 "${_shader_abs}" -o "${_spv_out}"
                DEPENDS "${_shader_abs}"
                COMMENT "[SPIR-V glslangValidator] Compilando ${_shader_rel} -> ${_shader_name}.spv"
                VERBATIM
            )
        endif()

        list(APPEND _PS2_COMPILED_SPV_FILES "${_spv_out}")
    endif()
endforeach()

add_custom_target(ps2_gs_shaders DEPENDS ${_PS2_COMPILED_SPV_FILES})

# ============================================================================
# 4. BIBLIOTECA CORE DO RUNTIME (SUPORTA BUILD INCREMENTAL DA FASE 1 À FASE 5)
# ============================================================================
set(PS2_CANONICAL_CORE_SOURCES
    "src/common/deflate_codec.cpp"
    "src/ee/dmac_walker.cpp"
    "src/ee/fastmem_arena.cpp"
    "src/ee/micro_fiber.cpp"
    "src/ee/ee_kernel.cpp"
    "src/ee/savestate.cpp"
    "src/vif_vu1/vif1_unpack_avx2.cpp"
    "src/vif_vu1/vu1_scene_probe.cpp"
    "src/vif_vu1/xgkick_parser.cpp"
    "src/vif_vu1/vu1_micro_jit.cpp"
    "src/gif/gif_arbitrator.cpp"
    "src/iop_hle/iop_core.cpp"
    "src/iop_hle/irx_loader.cpp"
    "src/iop_hle/r3000a_mini_jit.cpp"
    "src/iop_hle/cdvd_vfs.cpp"
    "src/iop_hle/mc_pad_hle.cpp"
    "src/iop_hle/spu2_avx2.cpp"
    "src/iop_hle/iop_subsystem.cpp"
    "src/iop_hle/iop_async_service.cpp"
    "src/gs_vk/vram_page_tracker.cpp"
    "src/gs_vk/gs_texture_key.cpp"
    "src/gs_vk/hd_tex_manager.cpp"
    "src/recomp/r5900_decoder.cpp"
    "src/recomp/elf_analyzer.cpp"
    "src/recomp/ssa_lifter_emitter.cpp"
    "src/host/audio_sink.cpp"
    "src/host/pss_ipu_decoder.cpp"
    "src/host/qa_dump.cpp"
    "src/host/vk_frame_graph.cpp"
    "src/host/vk_swapchain_host.cpp"
    "src/host/ps2_vm_runtime.cpp"
    "src/sdk/hook_registry.cpp"
    "src/sdk/pc_input_kit.cpp"
    "src/sdk/prompt_icons.cpp"
    "src/sdk/cursor_kit.cpp"
    "src/sdk/l10n_overlay_kit.cpp"
    "src/sdk/native_menu_kit.cpp"
)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/vif_vu1/vu1_micro_jit.cpp")
    if(MSVC AND NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/src/vif_vu1/vu1_micro_jit.cpp" PROPERTIES COMPILE_OPTIONS "/fp:precise")
    else()
        set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/src/vif_vu1/vu1_micro_jit.cpp" PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    endif()
endif()

if(_PS2_VULKAN_AVAILABLE)
    list(APPEND PS2_CANONICAL_CORE_SOURCES "src/gs_vk/vk_gs_renderer.cpp")
endif()

# Inclui automaticamente fontes C++20 geradas pelo recompilador AOT da VU1 caso o diretório exista
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/vif_vu1/generated_aot")
    file(GLOB _PS2_GENERATED_VU1_SRCS CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/vif_vu1/generated_aot/*.cpp"
    )
    if(_PS2_GENERATED_VU1_SRCS)
        if(MSVC AND NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            set_source_files_properties(${_PS2_GENERATED_VU1_SRCS} PROPERTIES COMPILE_OPTIONS "/fp:precise")
        else()
            set_source_files_properties(${_PS2_GENERATED_VU1_SRCS} PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
        endif()
    endif()
    list(APPEND PS2_CANONICAL_CORE_SOURCES ${_PS2_GENERATED_VU1_SRCS})
endif()

set(_PS2_EXISTING_CORE_SOURCES "")
foreach(_src_item IN LISTS PS2_CANONICAL_CORE_SOURCES)
    if(IS_ABSOLUTE "${_src_item}")
        set(_src_full "${_src_item}")
    else()
        set(_src_full "${CMAKE_CURRENT_SOURCE_DIR}/${_src_item}")
    endif()
    if(EXISTS "${_src_full}")
        list(APPEND _PS2_EXISTING_CORE_SOURCES "${_src_full}")
    endif()
endforeach()

if(_PS2_EXISTING_CORE_SOURCES)
    add_library(ps2_recomp_core STATIC ${_PS2_EXISTING_CORE_SOURCES})
    add_dependencies(ps2_recomp_core ps2_gs_shaders)
    target_include_directories(ps2_recomp_core PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/tools/vu1_aot_compiler"
    )
    target_compile_definitions(ps2_recomp_core PUBLIC
        PS2_SHADER_BIN_DIR="${PS2_SHADER_OUTPUT_DIR}"
    )
    target_link_libraries(ps2_recomp_core
        PUBLIC
            Threads::Threads
        PRIVATE
            ps2_compiler_flags
    )
    if(_PS2_VULKAN_AVAILABLE)
        target_link_libraries(ps2_recomp_core PUBLIC Vulkan::Vulkan)
    endif()
    if(WIN32)
        target_link_libraries(ps2_recomp_core PUBLIC ole32 user32 gdi32)
    endif()
else()
    # Permite que o CMake configure e rode os testes já na Fase 1 (estágio header-only / bootstrapping)
    add_library(ps2_recomp_core INTERFACE)
    add_dependencies(ps2_recomp_core ps2_gs_shaders)
    target_include_directories(ps2_recomp_core INTERFACE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/tools/vu1_aot_compiler"
    )
    target_compile_definitions(ps2_recomp_core INTERFACE
        PS2_SHADER_BIN_DIR="${PS2_SHADER_OUTPUT_DIR}"
    )
    target_link_libraries(ps2_recomp_core INTERFACE Threads::Threads)
    if(_PS2_VULKAN_AVAILABLE)
        target_link_libraries(ps2_recomp_core INTERFACE Vulkan::Vulkan)
    endif()
endif()

# ============================================================================
# 5. FERRAMENTA RECOMPILADORA AOT DA VU1 (QUANDO IMPLEMENTADA NA FASE 3)
# ============================================================================
if(PS2_BUILD_TOOLS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/vu1_aot_compiler/vu1_cpp_emitter.cpp")
    add_executable(vu1_aot_compiler
        "${CMAKE_CURRENT_SOURCE_DIR}/tools/vu1_aot_compiler/vu1_cpp_emitter.cpp"
    )
    target_include_directories(vu1_aot_compiler PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/tools/vu1_aot_compiler"
    )
    target_link_libraries(vu1_aot_compiler PRIVATE ps2_compiler_flags Threads::Threads)
endif()

if(PS2_BUILD_TOOLS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/ps2_next_recomp/main.cpp")
    add_executable(ps2_next_recomp
        "${CMAKE_CURRENT_SOURCE_DIR}/tools/ps2_next_recomp/main.cpp"
    )
    target_link_libraries(ps2_next_recomp PRIVATE ps2_recomp_core ps2_compiler_flags Threads::Threads)
endif()

if(PS2_BUILD_TOOLS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/ps2_next_host/main.cpp")
    add_executable(ps2_next_host
        "${CMAKE_CURRENT_SOURCE_DIR}/tools/ps2_next_host/main.cpp"
    )
    target_link_libraries(ps2_next_host PRIVATE ps2_recomp_core ps2_compiler_flags Threads::Threads)
endif()

# ============================================================================
# 6. REGISTRO DAS 3 SUÍTES DE TESTES UNITÁRIOS NO CTEST (FASES 1 A 5)
# ============================================================================
include(CTest)

if(BUILD_TESTING AND PS2_BUILD_TESTS)
    if(PS2_USE_GTEST)
        find_package(GTest REQUIRED)
        include(GoogleTest)
    endif()

    function(ps2_register_test_suite TARGET_NAME SOURCE_BASENAME TEST_LABELS)
        # Aceita o arquivo tanto em tests/<nome>.cpp quanto na raiz durante o setup inicial
        set(_candidate_tests "${CMAKE_CURRENT_SOURCE_DIR}/tests/${SOURCE_BASENAME}")
        set(_candidate_root  "${CMAKE_CURRENT_SOURCE_DIR}/${SOURCE_BASENAME}")

        if(EXISTS "${_candidate_tests}")
            set(_resolved_src "${_candidate_tests}")
        elseif(EXISTS "${_candidate_root}")
            set(_resolved_src "${_candidate_root}")
        else()
            message(STATUS "[PS2Recomp] Suíte '${SOURCE_BASENAME}' ainda não presente em tests/; pulando target ${TARGET_NAME}.")
            return()
        endif()

        add_executable(${TARGET_NAME} "${_resolved_src}")
        target_link_libraries(${TARGET_NAME} PRIVATE ps2_recomp_core ps2_compiler_flags Threads::Threads)

        # Os arquivos de teste usam conversões numéricas controladas de bit-patterns; desativa -Wconversion só no runner
        if(NOT MSVC)
            target_compile_options(${TARGET_NAME} PRIVATE -Wno-conversion)
        endif()

        if(PS2_USE_GTEST)
            target_compile_definitions(${TARGET_NAME} PRIVATE PS2_USE_GTEST=1)
            target_link_libraries(${TARGET_NAME} PRIVATE GTest::gtest_main)
            gtest_discover_tests(${TARGET_NAME}
                PROPERTIES
                    LABELS "${TEST_LABELS}"
                    TIMEOUT 60
            )
        else()
            add_test(NAME ${TARGET_NAME} COMMAND ${TARGET_NAME})
            set_tests_properties(${TARGET_NAME} PROPERTIES
                LABELS "${TEST_LABELS}"
                TIMEOUT 60
            )
        endif()
    endfunction()

    ps2_register_test_suite(ps2_phase1_phase2_tests "ps2_phase1_phase2_tests.cpp" "Phase1;Phase2;SIMD;VIF1")
    ps2_register_test_suite(ps2_phase3_phase4_tests "ps2_phase3_phase4_tests.cpp" "Phase3;Phase4;VU1AOT;GSSwizzle")
    ps2_register_test_suite(ps2_phase5_tests        "ps2_phase5_tests.cpp"        "Phase5;GSPixelPipeline;VulkanROV")
    ps2_register_test_suite(ps2_vulkan_headless_smoke_test "ps2_vulkan_headless_smoke_test.cpp" "Phase5;VulkanHeadless;Integration")
    ps2_register_test_suite(ps2_vu1_aot_strict_tests "ps2_vu1_aot_strict_tests.cpp" "Phase3;VU1AOT;Strict")
    ps2_register_test_suite(ps2_hd_tex_dynamic_vk_tests "ps2_hd_tex_dynamic_vk_tests.cpp" "Phase1;HdTextures;XXH3;BC7;PNG;PipelineCache")
    ps2_register_test_suite(ps2_fastmem_tests "ps2_fastmem_tests.cpp" "Phase2;FastMem;MicroFiber;FlatFnTable;VEH")
    ps2_register_test_suite(ps2_ee_kernel_tests "ps2_ee_kernel_tests.cpp" "Phase2;EeKernel;Syscalls;SaveState;LZ4")
    ps2_register_test_suite(ps2_iop_irx_jit_tests "ps2_iop_irx_jit_tests.cpp" "Phase3;IOP;IRX;R3000AJIT;CDVD;CHD;MemoryCard")
    ps2_register_test_suite(ps2_spu2_avx2_tests "ps2_spu2_avx2_tests.cpp" "Phase3;SPU2;AVX2;ADPCM;Reverb;SaveStateV11")
    ps2_register_test_suite(ps2_elf_cfg_ssa_tests "ps2_elf_cfg_ssa_tests.cpp" "Phase4;ELF;CFG;JumpTable;SonySDK;R5900;MMI;VU0")
    ps2_register_test_suite(ps2_r5900_vu0_lifter_tests "ps2_r5900_vu0_lifter_tests.cpp" "Phase4;SSA;AOT;R5900;MMI;COP1;VU0;VU1MicroJit")
    if(TARGET ps2_r5900_vu0_lifter_tests)
        target_compile_definitions(ps2_r5900_vu0_lifter_tests PRIVATE
            PS2_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
            PS2_BINARY_DIR="${CMAKE_CURRENT_BINARY_DIR}"
            PS2_CXX_COMPILER="${CMAKE_CXX_COMPILER}"
        )
        if(TARGET ps2_next_recomp)
            add_dependencies(ps2_r5900_vu0_lifter_tests ps2_next_recomp)
        endif()
    endif()
    ps2_register_test_suite(ps2_host_audio_fmv_qa_tests "ps2_host_audio_fmv_qa_tests.cpp" "Phase5;Host;AudioSink;PSS;MPEG2;IPU;BLAKE3;QaDump")
    ps2_register_test_suite(ps2_host_swapchain_hdr_tests "ps2_host_swapchain_hdr_tests.cpp" "Phase5;Host;FrameGraph;SmoothMotion;HDR10;scRGB;Swapchain;AgyVision")
    if(TARGET ps2_host_swapchain_hdr_tests AND TARGET ps2_next_host)
        target_compile_definitions(ps2_host_swapchain_hdr_tests PRIVATE
            PS2_HOST_EXE="$<TARGET_FILE:ps2_next_host>"
        )
        add_dependencies(ps2_host_swapchain_hdr_tests ps2_next_host)
    endif()
    ps2_register_test_suite(ps2_port_sdk_tests "ps2_port_sdk_tests.cpp" "Phase6;PortSDK;Hooks;NativeMenu;PcInput;PromptIcons;Cursor;L10nVWF")
    ps2_register_test_suite(ps2_vm_runtime_tests "ps2_vm_runtime_tests.cpp" "Phase7;VmRuntime;EeKernel;Dmac10Ch;IopHooks;Spu2Bus;SifRpc;Vif1Vu1Gif;MpegHle")
    ps2_register_test_suite(ps2_nextgen_postfx_tests "ps2_nextgen_postfx_tests.cpp" "Phase8;PostFX;GTAO;SSGI;PCSS;VolFog;Bloom;DLAA;RCAS;BandwidthOpt;AgyVision")
    if(TARGET ps2_nextgen_postfx_tests AND TARGET ps2_next_host)
        target_compile_definitions(ps2_nextgen_postfx_tests PRIVATE
            PS2_HOST_EXE="$<TARGET_FILE:ps2_next_host>"
        )
        add_dependencies(ps2_nextgen_postfx_tests ps2_next_host)
    endif()
    ps2_register_test_suite(ps2_phase9a_perf_splitrate_tests "ps2_phase9a_perf_splitrate_tests.cpp" "Phase9A;VU1Gen;SmoothMotion;SplitRateCamera;FastRop2DFade;PSMZ32;AsyncFrameGraph")
    ps2_register_test_suite(ps2_phase9b_visual_audio_bc7_tests "ps2_phase9b_visual_audio_bc7_tests.cpp" "Phase9B;Vu1SceneProbe;SSR;AutoExposure;BC7Baker;PbrCompanion;Spu2HiFi;Binaural;PssDeblock")
    if(TARGET ps2_phase9b_visual_audio_bc7_tests AND TARGET ps2_next_host)
        target_compile_definitions(ps2_phase9b_visual_audio_bc7_tests PRIVATE
            PS2_HOST_EXE="$<TARGET_FILE:ps2_next_host>"
        )
        add_dependencies(ps2_phase9b_visual_audio_bc7_tests ps2_next_host)
    endif()
endif()

# ============================================================================
# 7. SUMÁRIO DE DIAGNÓSTICO PARA O AGENTE NEON
# ============================================================================
list(LENGTH _PS2_EXISTING_CORE_SOURCES _PS2_NUM_CORE_SRCS)
list(LENGTH _PS2_COMPILED_SPV_FILES    _PS2_NUM_SHADERS)
if(PS2_USE_GTEST)
    set(_PS2_HARNESS_LABEL "GoogleTest (GTest::gtest_main)")
else()
    set(_PS2_HARNESS_LABEL "Standalone Zero-Dependency")
endif()

message(STATUS "------------------------------------------------------------------")
message(STATUS "[PS2Recomp] C++20 Compiler      : ${CMAKE_CXX_COMPILER_ID} (${CMAKE_CXX_COMPILER_VERSION})")
message(STATUS "[PS2Recomp] AVX2/FMA Enabled    : ${PS2_ENABLE_AVX2} (x86_64=${_PS2_IS_X86})")
message(STATUS "[PS2Recomp] Vulkan 1.3 Found    : ${_PS2_VULKAN_AVAILABLE}")
message(STATUS "[PS2Recomp] SPIR-V Compiler     : ${_PS2_SPIRV_COMPILER_DISPLAY}")
message(STATUS "[PS2Recomp] Active Core Sources : ${_PS2_NUM_CORE_SRCS} .cpp file(s) | ${_PS2_NUM_SHADERS} SPIR-V shader(s)")
message(STATUS "[PS2Recomp] Test Harness Mode   : ${_PS2_HARNESS_LABEL}")
message(STATUS "------------------------------------------------------------------")
