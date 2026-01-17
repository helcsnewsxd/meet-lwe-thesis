cmake_minimum_required(VERSION 3.14)

include(cmake/prelude.cmake)

project(
    lwe
    VERSION 0.1.0
    DESCRIPTION "LWE module containing combinatorial attacks"
    HOMEPAGE_URL "https://github.com/helcsnewsxd/meet-lwe-thesis/tree/main"
    LANGUAGES CXX
)

include(cmake/project-is-top-level.cmake)
include(cmake/variables.cmake)

# ---- Awesome Doxygen ----

include(FetchContent)
fetchcontent_declare(doxygen-awesome-css URL
                     https://github.com/jothepro/doxygen-awesome-css/archive/refs/heads/main.zip)
fetchcontent_makeavailable(doxygen-awesome-css)

fetchcontent_getproperties(doxygen-awesome-css SOURCE_DIR AWESOME_CSS_DIR)

set(DOXYFILE_IN ${CMAKE_CURRENT_SOURCE_DIR}/docs/Doxyfile.in)
set(DOXYFILE_OUT ${CMAKE_CURRENT_BINARY_DIR}/Doxyfile)
configure_file(${DOXYFILE_IN} ${DOXYFILE_OUT} @ONLY)

# ---- Declare library ----

add_library(
    lwe_lwe
    source/lwe.cpp
    source/binomial.cpp
    source/dict.cpp
    source/binary.cpp
    source/ternary.cpp
    source/hash.cpp
    source/odlyzko.cpp
    source/howgrave_graham.cpp
    source/meet_lwe.cpp
    source/internal/MurmurHash3.cpp
)
add_library(lwe::lwe ALIAS lwe_lwe)

include(GenerateExportHeader)
generate_export_header(
    lwe_lwe
    BASE_NAME lwe
    EXPORT_FILE_NAME export/lwe/lwe_export.hpp
    CUSTOM_CONTENT_FROM_VARIABLE pragma_suppress_c4251
)

if(NOT BUILD_SHARED_LIBS)
  target_compile_definitions(lwe_lwe PUBLIC LWE_STATIC_DEFINE)
endif()

set_target_properties(
    lwe_lwe PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES
    VERSION "${PROJECT_VERSION}"
    SOVERSION "${PROJECT_VERSION_MAJOR}"
    EXPORT_NAME lwe
    OUTPUT_NAME lwe
)

target_include_directories(
    lwe_lwe ${warning_guard}
    PUBLIC
    "\$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
)

target_include_directories(
    lwe_lwe SYSTEM
    PUBLIC
    "\$<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/export>"
)

target_compile_features(lwe_lwe PUBLIC cxx_std_23)

find_package(fmt REQUIRED)
find_package(spdlog REQUIRED)
find_path(GTL_INCLUDE_DIRS "gtl/phmap.hpp" REQUIRED)
find_package(OpenMP REQUIRED)
find_package(CLI11 REQUIRED)
find_package(xxHash REQUIRED)
target_link_libraries(lwe_lwe PRIVATE fmt::fmt)
target_link_libraries(lwe_lwe PUBLIC spdlog::spdlog)
target_include_directories(lwe_lwe SYSTEM PRIVATE ${GTL_INCLUDE_DIRS})
target_link_libraries(lwe_lwe PUBLIC OpenMP::OpenMP_CXX)
target_link_libraries(lwe_lwe PUBLIC CLI11::CLI11)
target_link_libraries(lwe_lwe PRIVATE xxHash::xxhash)

# ---- Install rules ----

if(NOT CMAKE_SKIP_INSTALL_RULES)
  include(cmake/install-rules.cmake)
endif()

# ---- Applications ----

add_subdirectory(apps)

# ---- Developer mode ----

if(NOT lwe_DEVELOPER_MODE)
  return()
elseif(NOT PROJECT_IS_TOP_LEVEL)
  message(
      AUTHOR_WARNING
      "Developer mode is intended for developers of lwe"
  )
endif()

include(cmake/dev-mode.cmake)

