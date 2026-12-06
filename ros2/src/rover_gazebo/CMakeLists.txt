cmake_minimum_required(VERSION 3.16)
project(rover_gazebo)

find_package(ament_cmake REQUIRED)

install(DIRECTORY urdf launch worlds config
  DESTINATION share/${PROJECT_NAME})

ament_package()
