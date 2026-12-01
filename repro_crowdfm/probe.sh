source /opt/ros/noetic/setup.bash; source /root/crowd_fm_ws/devel/setup.bash
export ROS_MASTER_URI=http://localhost:11411 GAZEBO_MASTER_URI=http://localhost:11445
export LD_LIBRARY_PATH=/root/crowd_fm_ws/repro/kobuki_ws/devel/lib:$LD_LIBRARY_PATH  # libgazebo_ros_kobuki.so (not shipped in the container)
cd /root/crowd_fm_ws
roslaunch repro/pedsim_nav_headless.launch gui:=false map_file:=/root/crowd_fm_ws/src/robot_gazebo/maps/gazebo_frieburg/gazebo_frieburg.yaml world_name:=/root/crowd_fm_ws/src/pedsim_ros_with_gazebo/pedsim_gazebo_plugin/worlds/freiburg.world scene_file:=/root/crowd_fm_ws/src/pedsim_ros_with_gazebo/pedsim_simulator/scenarios/freiburg/freiburg_35.xml pose_initial_x:=8.575 pose_initial_y:=13.325 initial_pose_x:=5.575 initial_pose_y:=-3.675 > /root/crowd_fm_ws/repro/probe.log 2>&1 &
sleep 40
echo "== topics"; rostopic list | grep -E "scan|odom|clock|sensors"
echo "== scan"; timeout 8 rostopic hz /scan 2>&1 | tail -3
echo "== odom"; timeout 8 rostopic hz /odom 2>&1 | tail -3
echo "== tf"; timeout 5 rosrun tf tf_echo map base_footprint 2>&1 | head -5
gz model -l 2>&1 | grep -i mobile
