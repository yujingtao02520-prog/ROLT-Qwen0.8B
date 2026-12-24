#!/usr/bin/env bash
set -eu
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 MUJOCO_GL=egl
d=outputs/libero_0.8b_3000steps
r=outputs/stages
mkdir -p $r
exec 9>$r/lock
flock -n 9 || exit 2
exec >$r/run.log 2>&1
cp -n $d/metrics_detail.jsonl $r/original.jsonl
sed '/import numpy as np/a import torch; torch.serialization.add_safe_globals([np.core.multiarray._reconstruct,np.ndarray,np.dtype,type(np.dtype("float64")),type(np.dtype("float32"))])
/summary\["episodes"\].append(rec)/a\                    (out_dir / "progress.json").write_text(json.dumps(summary))' scripts/eval_libero_video.py > scripts/stage_video.py
for i in 500 1000 1500 2000 2500 3000; do
 [ ! -f $r/$i/summary_video.json ] || continue
 if [ ! -f $d/checkpoint-$i/model.safetensors ]; then
  echo resume
  bash scripts/train_libero_0.8b_5090.sh 3000 >$r/resume.log 2>&1
 fi
 echo eval $i
 cp -n $d/dataset_stats.json $d/checkpoint-$i/
 envs/libero/bin/python scripts/stage_video.py --model $d/checkpoint-$i --server_python envs/train/bin/python --server_script scripts/serve_libero_hf.py --plan_ahead 3 --plan_ahead_prefix --tasks_per_suite 2 --episodes_per_task 2 --out $r/$i
done
echo DONE

