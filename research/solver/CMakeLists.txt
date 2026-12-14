add_executable(solver_bench benchmark.cpp)
target_include_directories(solver_bench PRIVATE
    ${PROJECT_SOURCE_DIR}/src ${GDAL_INCLUDE_DIR} ${Boost_INCLUDE_DIRS})
target_link_libraries(solver_bench PRIVATE ninja)
