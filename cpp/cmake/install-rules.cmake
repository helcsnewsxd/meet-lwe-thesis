if(PROJECT_IS_TOP_LEVEL)
  set(
      CMAKE_INSTALL_INCLUDEDIR "include/lwe-${PROJECT_VERSION}"
      CACHE STRING ""
  )
  set_property(CACHE CMAKE_INSTALL_INCLUDEDIR PROPERTY TYPE PATH)
endif()

include(CMakePackageConfigHelpers)
include(GNUInstallDirs)

# find_package(<package>) call for consumers to find this project
# should match the name of variable set in the install-config.cmake script
set(package lwe)

install(
    DIRECTORY
    include/
    "${PROJECT_BINARY_DIR}/export/"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    COMPONENT lwe_Development
)

install(
    TARGETS lwe_lwe
    EXPORT lweTargets
    RUNTIME #
    COMPONENT lwe_Runtime
    LIBRARY #
    COMPONENT lwe_Runtime
    NAMELINK_COMPONENT lwe_Development
    ARCHIVE #
    COMPONENT lwe_Development
    INCLUDES #
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
)

write_basic_package_version_file(
    "${package}ConfigVersion.cmake"
    COMPATIBILITY SameMajorVersion
)

# Allow package maintainers to freely override the path for the configs
set(
    lwe_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/${package}"
    CACHE STRING "CMake package config location relative to the install prefix"
)
set_property(CACHE lwe_INSTALL_CMAKEDIR PROPERTY TYPE PATH)
mark_as_advanced(lwe_INSTALL_CMAKEDIR)

install(
    FILES cmake/install-config.cmake
    DESTINATION "${lwe_INSTALL_CMAKEDIR}"
    RENAME "${package}Config.cmake"
    COMPONENT lwe_Development
)

install(
    FILES "${PROJECT_BINARY_DIR}/${package}ConfigVersion.cmake"
    DESTINATION "${lwe_INSTALL_CMAKEDIR}"
    COMPONENT lwe_Development
)

install(
    EXPORT lweTargets
    NAMESPACE lwe::
    DESTINATION "${lwe_INSTALL_CMAKEDIR}"
    COMPONENT lwe_Development
)

if(PROJECT_IS_TOP_LEVEL)
  include(CPack)
endif()
