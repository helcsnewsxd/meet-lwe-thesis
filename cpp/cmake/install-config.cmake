set(lwe_FOUND YES)

include(CMakeFindDependencyMacro)
find_dependency(fmt)
find_dependency(Eigen3)

if(lwe_FOUND)
  include("${CMAKE_CURRENT_LIST_DIR}/lweTargets.cmake")
endif()
