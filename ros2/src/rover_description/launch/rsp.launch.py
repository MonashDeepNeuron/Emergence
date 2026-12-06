"""robot_state_publisher for the rover. Included by the sim and real-robot launch files.

ros2 launch rover_description rsp.launch.py [model:=<xacro file>] [use_sim_time:=true]
`model` defaults to the plain robot model; the simulator passes its own xacro that adds Gazebo plugins.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    default_model = os.path.join(
        get_package_share_directory('rover_description'), 'urdf', 'rover.urdf.xacro')
    use_sim_time = LaunchConfiguration('use_sim_time')

    robot_description = ParameterValue(
        Command(['xacro ', LaunchConfiguration('model')]), value_type=str)

    return LaunchDescription([
        DeclareLaunchArgument('model', default_value=default_model),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            parameters=[{'robot_description': robot_description, 'use_sim_time': use_sim_time}],
            output='screen',
        ),
    ])
