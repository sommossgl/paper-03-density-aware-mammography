# Server deployment workflow (paper-03)

Workflow split:
- **M5 Pro (laptop)**: data preparation, manifest building, smoke tests, result analysis
- **Server (Windows + RTX 5070 Ti)**: long training, full ablation sweeps

Server arrives day after tomorrow. This folder holds the scripts that
bootstrap the server and sync data, code, and weights between the two
machines. SSH access is local-only (no public IP), so we use direct
SSH with key auth, optionally via Tailscale or LAN.

## Files

- `setup_server.sh` - bootstrap Python env on server (run on server, once)
- `sync_data_to_server.sh` - rsync local datasets to server (run on M5 Pro)
- `run_remote_training.sh` - SSH-execute a training run on server (run on M5 Pro)
- `pull_results.sh` - rsync server `runs/` back to M5 Pro (run on M5 Pro)

## Server prerequisites (verify before running setup_server.sh)

Run on the server:

```bash
nvcc --version         # Expect CUDA 12.x
nvidia-smi             # Expect RTX 5070 Ti detected
python --version       # Expect Python 3.10+
```

If the server is Windows native, install OpenSSH Server through
Settings -> Apps -> Optional features. If using WSL2, install Ubuntu
22.04 and run all scripts inside the Ubuntu shell.

## Configuration

Set these env vars on the M5 Pro before running any sync script:

```bash
export PAPER03_SERVER_USER=<server_username>
export PAPER03_SERVER_HOST=<server_ip_or_tailscale_name>
export PAPER03_SERVER_PORT=22
export PAPER03_SERVER_REPO_DIR=/home/$USER/paper-03
export PAPER03_SERVER_DATA_DIR=/home/$USER/paper-03/data
```

If using Windows native (no WSL2), adjust paths and use PowerShell-friendly
syntax. The bash scripts work in WSL2 and Git Bash.

## First-time bootstrap (one-time setup)

1. Generate SSH key on M5 Pro and copy public key to server's
   `~/.ssh/authorized_keys`.
2. From M5 Pro, verify SSH:

   ```bash
   ssh -p $PAPER03_SERVER_PORT $PAPER03_SERVER_USER@$PAPER03_SERVER_HOST 'echo OK'
   ```

3. Clone the code repo on the server:

   ```bash
   ssh $PAPER03_SERVER_USER@$PAPER03_SERVER_HOST \
       'git clone https://github.com/sommossgl/paper-03-density-aware-mammography.git $PAPER03_SERVER_REPO_DIR'
   ```

4. Run setup_server.sh on the server (over SSH or directly):

   ```bash
   ssh $PAPER03_SERVER_USER@$PAPER03_SERVER_HOST \
       'cd $PAPER03_SERVER_REPO_DIR && bash deploy/setup_server.sh'
   ```

5. Sync datasets from M5 Pro:

   ```bash
   bash deploy/sync_data_to_server.sh
   ```

   This rsyncs `data/raw/`, `data/processed/`, and `training/pretrained_weights/`.
   First-time transfer of approximately 200 GB will take 30 minutes to a few
   hours depending on network speed.

## Running a training job remotely

```bash
bash deploy/run_remote_training.sh \
    --backbone mammo_clip \
    --manifest data/processed/cbis_baseline_train.csv \
    --val_manifest data/processed/cbis_baseline_val.csv \
    --epochs 30 \
    --batch_size 32 \
    --output_dir runs/cbis_mammoclip_seed42
```

Output streams to terminal and is also tee'd to a log file on the server.

## Pulling results back

```bash
bash deploy/pull_results.sh
```

Rsyncs only the `runs/` folder back to M5 Pro for analysis with eval.py.

## RTX 5070 Ti vs A100 throughput note

The server's RTX 5070 Ti runs at roughly 10x slower than an A100 for our
workload. The Hydra-style 186-run plan in `training/configs/` was written
for a 4xA100 cloud burst. On the server we recommend reducing scope:

- A1 backbone benchmark: 5 backbones x 1 fold x 1 seed = 5 runs (not 90)
- A2 loss ablation: 3 losses x top-1 backbone x 3 seeds = 9 runs (not 18)
- A3 aux weight: 4 lambda x 1 backbone x 1 seed = 4 runs (not 24)
- A4 resolution: skip if needed
- A5 mass vs calc: 2 runs
- A6 pretraining domain: 3 runs (one per domain class)
- Cross-population: 4 main directions x 1 seed = 4 runs

Reduced total: approximately 27 runs, 30 to 50 GPU-hours on RTX 5070 Ti,
roughly 2 to 4 days of continuous training. This trades full-coverage
ablation for a budget of 0 USD cloud cost.

If the timeline ever gets tight, top up with a small cloud A100 burst
for the most reviewer-visible cells (the A1 6-backbone benchmark x 3 seeds).
