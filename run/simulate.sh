cd /home/ydyl/FoveaFlow
PYTHONPATH=/home/ydyl/FoveaFlow:$PYTHONPATH \
/home/ydyl/FoveaFlow/.venv/bin/python experiments/run_pipeline.py \
  --data_path ./data/Sintel/training \
  --scene alley_1 \
  --gaze_mode saliency \
  --gaze_track track \
  --sim_count 3 \
  --num_frames 100 \
  --output_dir ./results