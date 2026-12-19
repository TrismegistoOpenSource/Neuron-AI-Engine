# SPDX-License-Identifier: MIT
# Costruisce libneuron-ia: llama.cpp (sorgente fissato, FUORI da sourcecode/) + neuron_ia.c in UN solo file
# (niente librerie con nomi comuni accanto, D-218). Si usa da scripts/ia/costruisci-libreria.sh.
cmake_minimum_required(VERSION 3.21)
project(neuron-ia C CXX)

set(NEURON_LLAMA_DIR "" CACHE PATH "cartella del sorgente di llama.cpp")
set(NEURON_LLAMA_VERSIONE "sconosciuta" CACHE STRING "versione di llama.cpp, per la diagnostica")
if(NOT EXISTS "${NEURON_LLAMA_DIR}/CMakeLists.txt")
  message(FATAL_ERROR "NEURON_LLAMA_DIR non punta al sorgente di llama.cpp")
endif()

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)  # serve il ciclo MTP (common/speculative.cpp); il resto lo scarta il linker
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_MTMD ON CACHE BOOL "" FORCE)      # Vision: la parte che fa leggere le immagini
set(MTMD_VIDEO OFF CACHE BOOL "" FORCE)           # niente video: cercherebbe ffmpeg e lancerebbe processi
set(LLAMA_SUBPROCESS OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)        # senza, si aggancia all'OpenSSL di Homebrew e sugli altri Mac non parte
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)           # nessuna rete dentro il motore
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)          # non ottimizzare per il processore di chi compila
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)          # niente libgomp: un computer Linux sprovvisto di OpenMP non deve bloccarsi
set(GGML_METAL_EMBED_LIBRARY ON CACHE BOOL "" FORCE)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

if(NOT MSVC)
  # il file si pubblica: niente percorsi di chi compila dentro (__FILE__, assert)
  add_compile_options("-ffile-prefix-map=${NEURON_LLAMA_DIR}=llama.cpp" "-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=neuron-ia" "-ffile-prefix-map=${CMAKE_BINARY_DIR}=build")
endif()

add_subdirectory("${NEURON_LLAMA_DIR}" "${CMAKE_BINARY_DIR}/llama" EXCLUDE_FROM_ALL)

add_library(neuron-ia SHARED neuron_ia.c neuron_testo.cpp)
target_compile_features(neuron-ia PRIVATE cxx_std_17)
target_include_directories(neuron-ia PRIVATE "${NEURON_LLAMA_DIR}/include" "${NEURON_LLAMA_DIR}/ggml/include")
target_compile_definitions(neuron-ia PRIVATE "NI_LLAMA_VERSIONE=\"${NEURON_LLAMA_VERSIONE}\"")
target_link_libraries(neuron-ia PRIVATE mtmd llama-common llama)
if(APPLE)
  set_target_properties(neuron-ia PROPERTIES INSTALL_NAME_DIR "@rpath" BUILD_WITH_INSTALL_RPATH ON)
  target_link_options(neuron-ia PRIVATE -Wl,-dead_strip)
endif()
if(WIN32)
  set_target_properties(neuron-ia PROPERTIES PREFIX "")  # neuron-ia.dll, il nome che cerca internal/ia/llamacpp
endif()
if(WIN32 AND MINGW)
  # una DLL sola: libstdc++, libgcc e winpthread dentro, nessun'altra DLL accanto (D-218)
  target_link_options(neuron-ia PRIVATE -static -static-libgcc -static-libstdc++)
endif()
