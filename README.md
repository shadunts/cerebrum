# Cerebrum

RL agent diagnostic dashboard with SLM reasoning for episode playback.

![Dashboard Example](assets/dashboard_example.png)

## Setup

```bash
pip install -r requirements.txt
python3 run_dashboard.py --slm-model "Qwen/Qwen3-1.7B" --use-neuron --num-cores 2 --batch-size 1 --sequence-length 512
```

With custom checkpoint:
```bash
python3 run_dashboard.py --slm-model "Qwen/Qwen3-1.7B" --slm-checkpoint /path/to/checkpoint --use-neuron --num-cores 2 --batch-size 1 --sequence-length 512
```

Open `http://localhost:8000` in your browser.

