# Flags and rules for the game code (part of the game_code archive cache key in tools/build_game.py:
# editing this file rebuilds the archive).
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(ARCH_FLAGS -msse4.2 -maes -mpclmul -mf16c -mcx16)
include(CheckCXXSourceRuns)
if(NOT CMAKE_CROSSCOMPILING)
    check_cxx_source_runs("int main(){__builtin_cpu_init();return __builtin_cpu_supports(\"fma\")?0:1;}" OOT_HOST_HAS_FMA)
endif()
option(OOT_USE_HOST_FMA "Use hardware FMA on a compatible host CPU" ${OOT_HOST_HAS_FMA})
if(OOT_USE_HOST_FMA)
    list(APPEND ARCH_FLAGS -mfma)
endif()
# Preserve separate guest multiply/add rounding; explicit std::fma remains fused.
list(APPEND ARCH_FLAGS -ffp-contract=off)

if(OOT_GAME_LIB)
    add_library(game_code STATIC IMPORTED)
    set_target_properties(game_code PROPERTIES IMPORTED_LOCATION "${OOT_GAME_LIB}")
else()
    if(NOT GEN_DIR)
        message(FATAL_ERROR "Set GEN_DIR (generated code) or OOT_GAME_LIB; tools/build_game.py does this.")
    endif()
    file(GLOB GAME_SOURCES CONFIGURE_DEPENDS
         "${GEN_DIR}/main/*.cpp" "${GEN_DIR}/sdk/*.cpp" "${GEN_DIR}/subsdk0/*.cpp")
    add_library(game_code STATIC ${GAME_SOURCES})
    target_include_directories(game_code PRIVATE runtime)
    # -fno-slp-vectorize: generated code keeps guest registers in Cpu; merging two 8-byte register
    # loads into one 16-byte load right after the caller's 8-byte stores (x29/x30 in every prologue)
    # defeats store forwarding.
    target_compile_options(game_code PRIVATE -w ${ARCH_FLAGS} -fno-strict-aliasing -fno-slp-vectorize)
    # The game's code may assume that its memory accesses never touch a Cpu (runtime/ops.h, RT_CPU).
    option(OOT_CPU_MAY_ALIAS "Build the game's code without the promise that guest memory is not CPU state" OFF)
    target_compile_definitions(game_code PRIVATE RT_GUEST_CODE=1)
    if(OOT_CPU_MAY_ALIAS)
        target_compile_definitions(game_code PRIVATE RT_CPU_MAY_ALIAS=1)
    else()
        # (the compiler stops asking whether a pointer was kept after 100 uses of it, and a generated function uses
        # its Cpu pointer thousands of times: with the default the promise changed nothing at all)
        set(OOT_NOALIAS_FLAGS "-mllvm -capture-tracking-max-uses-to-explore=1000000")
    endif()
    # Single huge functions: optimization time grows superlinearly, so build them at -O1.
    # Profile-guided optimisation (tools/build_game.py): OOT_PGO=generate counts where the game's time goes
    # (a training build); OOT_PGO=<file.profdata> builds with those counts, so the hot code is laid out and
    # inlined for how the game is played. Functions the training never ran have no profile and are built as
    # without one.
    set(OOT_PGO "" CACHE STRING "generate, or a .profdata file")
    if(OOT_PGO STREQUAL "generate")
        target_compile_options(game_code PRIVATE -fprofile-instr-generate)
    elseif(OOT_PGO)
        target_compile_options(game_code PRIVATE "-fprofile-instr-use=${OOT_PGO}")
    endif()
    # Three kinds of generated file. The code the game spends its time in (the recompiler's --hot list; all of it when
    # there is no list for this game version): -O2. The rest, "_cold_": -O1 and the quick instruction selector, a
    # third less compiling for code that runs seldom or never. "_big_", one very large function each: -O1.
    # OOT_COLD_ALL (a measurement): everything but the big ones as the cold code is.
    option(OOT_COLD_ALL "Build all the game's code as its cold code is built" OFF)
    foreach(src ${GAME_SOURCES})
        if(src MATCHES "_big_[0-9]+\\.cpp$")
            set_source_files_properties(${src} PROPERTIES COMPILE_FLAGS "-O1 ${OOT_NOALIAS_FLAGS}")
        elseif(OOT_COLD_ALL OR src MATCHES "_cold_[0-9]+\\.cpp$")
            set_source_files_properties(${src} PROPERTIES COMPILE_FLAGS "-O1 -mllvm -fast-isel")
        else()
            set_source_files_properties(${src} PROPERTIES COMPILE_FLAGS "-O2 ${OOT_NOALIAS_FLAGS}")
        endif()
    endforeach()
endif()
