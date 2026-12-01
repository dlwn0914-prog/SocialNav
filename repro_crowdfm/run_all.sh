# Main reproduction runs (Tables I/II and V of Crowd-FM), sequential, resumable per CSV.
for cfg in full cost; do
  for world in freiburg cumberland; do
    bash /root/crowd_fm_ws/repro/run.sh $world 35 15 $cfg --timeout 150 >> /root/crowd_fm_ws/repro/run_all.log 2>&1
    bash /root/crowd_fm_ws/repro/cleanup.sh >/dev/null 2>&1
    sleep 5
  done
done
echo ALL_DONE >> /root/crowd_fm_ws/repro/run_all.log
