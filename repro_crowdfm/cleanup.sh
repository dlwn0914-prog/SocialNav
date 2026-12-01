#!/bin/bash
# Kill every process of the reproduction stack (and nothing else): those whose
# environment points at our Gazebo master port. The 11411 roscore is kept.
for p in /proc/[0-9]*; do
  pid=${p#/proc/}
  [ "$pid" = "$$" ] && continue
  if tr '\0' '\n' < $p/environ 2>/dev/null | grep -qx 'GAZEBO_MASTER_URI=http://localhost:11445'; then
    grep -q "rosmaster\|roscore\|rosout" $p/cmdline 2>/dev/null && continue
    kill -9 $pid 2>/dev/null && echo "killed $pid $(tr '\0' ' ' < $p/cmdline 2>/dev/null | cut -c1-60)"
  fi
done
