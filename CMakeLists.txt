cmake_minimum_required(VERSION 3.29)
project(IntroToAI_ASSignment2)

set(CMAKE_CXX_STANDARD 20)

# заголовки GLFW + GLAD (когда добавишь GLAD)
include_directories(
        ${CMAKE_SOURCE_DIR}/external/glfw/include
        ${CMAKE_SOURCE_DIR}/external/glad
)

add_executable(IntroToAI_ASSignment2
        main.cpp
        external/glad/gl.c
)

# где лежат .a файлы
target_link_directories(IntroToAI_ASSignment2 PRIVATE
        ${CMAKE_SOURCE_DIR}/external/glfw/lib
)

# линкуем GLFW и OpenGL
target_link_libraries(IntroToAI_ASSignment2
        glfw3       # это подцепит libglfw3.a
        opengl32    # системная либка под винду
)
