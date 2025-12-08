cd /home/ydyl/FoveaFlow
PYTHONPATH=/home/ydyl/FoveaFlow:$PYTHONPATH \
/home/ydyl/FoveaFlow/.venv/bin/python experiments/make_viz_video.py \
  --results_dir ./results \
  --scene alley_1 \
  --track track1 \
  --gt_path ./data/Sintel/training/final \
  --fps 10 \
  --smooth 0.7
# 如有多个运行目录，自动选最新的；或直接指定：
# --run_dir ./results/alley_1_track1_20241209_153045