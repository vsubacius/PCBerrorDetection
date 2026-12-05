# Embed the quantized student in .rodata. The ESP-DL component directory has to
# be looked up because its name depends on whether esp-dl was pulled in by the
# component manager (espressif__esp-dl) or vendored locally (esp-dl).
idf_build_get_property(component_targets __COMPONENT_TARGETS)
if("___idf_espressif__esp-dl" IN_LIST component_targets)
    idf_component_get_property(espdl_dir espressif__esp-dl COMPONENT_DIR)
elseif("___idf_esp-dl" IN_LIST component_targets)
    idf_component_get_property(espdl_dir esp-dl COMPONENT_DIR)
else()
    message(FATAL_ERROR "esp-dl component not found; run 'idf.py reconfigure'")
endif()
# utilities.cmake reads `cmake_dir` to find data_file_embed_asm_aligned.cmake.
set(cmake_dir ${espdl_dir}/fbs_loader/cmake)
include(${cmake_dir}/utilities.cmake)

# Must match the asm symbols in main.cpp: _binary_student_c2_espdl_start and
# _binary_boards_bin_start/_end. boards.bin comes from tools/make_boards.py.
# PCB_DATASET picks the model and boards: deeppcb (default, models/), pku
# (models/pku/, val boards) or pku_demo (models/pku_demo/, held-out test boards
# printed in color for the live demo).
# File names stay the same in every folder, so the asm symbols do not change.
#   idf.py -B build_pku -DPCB_DATASET=pku build
if(NOT DEFINED PCB_DATASET)
    set(PCB_DATASET deeppcb)
endif()
if(PCB_DATASET STREQUAL "pku")
    set(models_dir ${CMAKE_CURRENT_LIST_DIR}/../models/pku)
elseif(PCB_DATASET STREQUAL "pku_demo")
    set(models_dir ${CMAKE_CURRENT_LIST_DIR}/../models/pku_demo)
elseif(PCB_DATASET STREQUAL "pku_ablation" OR PCB_DATASET STREQUAL "pku_full")
    # pku_full = pku_ablation plus whole boards (models/pku_full/fullboard.bin)
    # for the phone page's full-board comparison (FULL_BOARD.md).
    # One flash holds every ablation model (models/pku_ablation/m_*.espdl);
    # 'm' switches between them and 'c' runs all of them on the same capture.
    set(models_dir ${CMAKE_CURRENT_LIST_DIR}/../models/pku_ablation)
elseif(PCB_DATASET STREQUAL "deeppcb")
    set(models_dir ${CMAKE_CURRENT_LIST_DIR}/../models)
else()
    message(FATAL_ERROR "PCB_DATASET must be deeppcb, pku, pku_demo, pku_ablation or pku_full, not '${PCB_DATASET}'")
endif()
message(STATUS "pcb_bench: dataset ${PCB_DATASET}, models from ${models_dir}")
set(model_file ${models_dir}/student_c2.espdl)
set(boards_file ${models_dir}/boards.bin)

idf_component_register(
    SRCS "main.cpp" "gate.cpp" "board.cpp" "boards.cpp" "live.cpp" "camera.cpp" "pcb_binarize.cpp" "phone.cpp" "fullboard.cpp"
    INCLUDE_DIRS "."
    REQUIRES esp-dl esp_timer esp32-camera esp_driver_usb_serial_jtag esp_wifi esp_http_server
             nvs_flash esp_netif esp_event espressif__esp_jpeg
)

if(PCB_DATASET STREQUAL "pku_ablation" OR PCB_DATASET STREQUAL "pku_full")
    foreach(m m_dkd m_hkd m_nokd m_inb m_base)
        target_add_aligned_binary_data(${COMPONENT_LIB} ${models_dir}/${m}.espdl BINARY)
    endforeach()
    target_compile_definitions(${COMPONENT_LIB} PRIVATE PCB_ABLATION=1)
    target_include_directories(${COMPONENT_LIB} PRIVATE ${models_dir})
else()
    target_add_aligned_binary_data(${COMPONENT_LIB} ${model_file} BINARY)
endif()
target_add_aligned_binary_data(${COMPONENT_LIB} ${boards_file} BINARY)
if(PCB_DATASET STREQUAL "pku_full")
    target_add_aligned_binary_data(${COMPONENT_LIB}
        ${CMAKE_CURRENT_LIST_DIR}/../models/pku_full/fullboard.bin BINARY)
    target_compile_definitions(${COMPONENT_LIB} PRIVATE PCB_FULLBOARD=1)
    message(STATUS "pcb_bench: FULL-BOARD build (models/pku_full/fullboard.bin)")
endif()
# PCB_PHONE=1: phone build (Wi-Fi hotspot + upload page, OV3660 off).
#   idf.py -B build_pku_ablation_phone -DPCB_DATASET=pku_ablation -DPCB_PHONE=1 build
if(PCB_PHONE)
    target_compile_definitions(${COMPONENT_LIB} PRIVATE PCB_PHONE=1)
    message(STATUS "pcb_bench: PHONE build (camera off, Wi-Fi upload)")
endif()
