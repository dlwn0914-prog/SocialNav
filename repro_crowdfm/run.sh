#!/bin/bash
# usage (inside crowd_fm_dev): bash repro/run.sh <world> <agents> <runs> <config> [extra args]
source /opt/ros/noetic/setup.bash
source /root/crowd_fm_ws/devel/setup.bash
export ROS_MASTER_URI=http://localhost:11411 GAZEBO_MASTER_URI=http://localhost:11445
export LD_LIBRARY_PATH=/root/crowd_fm_ws/repro/kobuki_ws/devel/lib:$LD_LIBRARY_PATH  # libgazebo_ros_kobuki.so (not shipped in the container)
export XLA_PYTHON_CLIENT_PREALLOCATE=false
cd /root/crowd_fm_ws
/usr/bin/python3 repro/repro_benchmark.py --world $1 --agents $2 --runs $3 --config $4 "${@:5}"
