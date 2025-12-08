cd /home/ydyl/FoveaFlow
PYTHONPATH=/home/ydyl/FoveaFlow:$PYTHONPATH \
python experiments/train.py \
  --data_path ./data/Sintel/training \
  --gt_root ./data/Sintel/training/final \
  --scene alley_1 \
  --use_direct \
  --gaze_mode random \
  --batch_size 4 \
  --epochs 50 \
  --use_gaze \
  --checkpoint_dir ./checkpoints/baseline