# Read-only: log which collision the kobuki bumper sensor touches (Gazebo contact topic), across Gazebo restarts.
export GAZEBO_MASTER_URI=http://localhost:11445
while true; do
  timeout 300 gz topic -e /gazebo/default/mobile_base/base_footprint/bumpers/contacts 2>/dev/null \
    | grep -E "collision[12]:" | grep -v -E "mobile_base::|ground_plane" | while read -r l; do echo "$(date +%H:%M:%S) $l"; done
  sleep 2
done
