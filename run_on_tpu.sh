git clone https://github.com/MixoMax/lc0-from-scratch.git
cd lc0-from-scratch
python3 -m pip install chess
export TPU_SKIP_MDS_QUERY=1
export TPU_CHIPS_PER_HOST_BOUNDS=1,1,1
export TPU_HOST_BOUNDS=1,1,1
export TPU_WORKER_ID=0
export TPU_WORKER_HOSTNAMES=localhost
export TPU_ACCELERATOR_TYPE=v5litepod-1
bash build.sh
python3 -u train.py --preset v5e --backend jax --engine fortran --dtype auto --workdir /tmp/lc0_run_3 --gdrive-dir /content/drive/MyDrive/lc0-from-scratch-v3 --mount-gdrive --gdrive-keep 0 --checkpoint-minutes 10 --log-seconds 30 --arch v2 --width 128 --blocks 20 --batch 4096 --visits 800 --inference-batch 2048 --capacity 12000000 --plies 320