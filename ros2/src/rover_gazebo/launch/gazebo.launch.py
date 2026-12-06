"""Launch Gazebo (gz-sim) with the rover, robot_state_publisher and the ROS<->gz bridge.

ros2 launch rover_gazebo gazebo.launch.py [gui:=false] [rviz:=true] [world:=/path/to.sdf]
Drive it: publish geometry_msgs/Twist on /cmd_vel.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import AppendEnvironmentVariable, DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory('rover_gazebo')
    description_pkg = get_package_share_directory('rover_description')
    sim_model = os.path.join(pkg, 'urdf', 'rover_sim.urdf.xacro')

    world = LaunchConfiguration('world')
    gui = LaunchConfiguration('gui')
    rviz = LaunchConfiguration('rviz')

    # -r: start running; -s: server only (headless)
    gz_args = PythonExpression([
        "'-r ' + ('' if '", gui, "' == 'true' else '-s ') + '", world, "'"])

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')),
        launch_arguments={'gz_args': gz_args, 'on_exit_shutdown': 'true'}.items(),
    )

    robot_state_publisher = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(description_pkg, 'launch', 'rsp.launch.py')),
        launch_arguments={'model': sim_model, 'use_sim_time': 'true'}.items(),
    )

    spawn = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=['-topic', 'robot_description', '-name', 'rover', '-z', '0.3'],
        output='screen',
    )

    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        parameters=[{'config_file': os.path.join(pkg, 'config', 'bridge.yaml'),
                     'use_sim_time': True}],
        output='screen',
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        parameters=[{'use_sim_time': True}],
        condition=IfCondition(rviz),
        output='screen',
    )

    return LaunchDescription([
        DeclareLaunchArgument('world', default_value=os.path.join(pkg, 'worlds', 'empty.sdf')),
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='false'),
        # lets gz resolve package://rover_description/meshes/... (gz searches <path>/rover_description/...)
        AppendEnvironmentVariable('GZ_SIM_RESOURCE_PATH', os.path.dirname(description_pkg)),
        gazebo,
        robot_state_publisher,
        spawn,
        bridge,
        rviz_node,
    ])
