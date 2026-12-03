file(GLOB EDGERT_TEST_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/test_*.cpp)
add_executable(edgert_tests ${EDGERT_TEST_SOURCES})
target_link_libraries(edgert_tests PRIVATE edgert GTest::gtest_main)
target_compile_options(edgert_tests PRIVATE ${EDGERT_WARNINGS})
# Tests that need generated model files look here and skip themselves if absent.
target_compile_definitions(edgert_tests PRIVATE EDGERT_MODELS_DIR="${PROJECT_SOURCE_DIR}/models")
include(GoogleTest)
gtest_discover_tests(edgert_tests DISCOVERY_TIMEOUT 60)
