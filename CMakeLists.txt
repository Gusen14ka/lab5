cmake_minimum_required(VERSION 3.16)
project(ZoutendijkSolver LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# MSVC-специфичные настройки
if(MSVC)
    # Отключаем предупреждение о небезопасных функциях CRT
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
    # Уровень предупреждений
    add_compile_options(/W3)
    # Кодировка исходников — UTF-8 (для кириллицы в комментариях)
    add_compile_options(/utf-8)
    # Оптимизация
    add_compile_options($<$<CONFIG:Release>:/O2>)
endif()

add_executable(zoutendijk main.cpp)

# Копируем input.txt в директорию сборки автоматически
configure_file(
    "${CMAKE_SOURCE_DIR}/input.txt"
    "${CMAKE_BINARY_DIR}/input.txt"
    COPYONLY
)

message(STATUS "Компилятор: ${CMAKE_CXX_COMPILER_ID}")
message(STATUS "Стандарт C++: ${CMAKE_CXX_STANDARD}")
