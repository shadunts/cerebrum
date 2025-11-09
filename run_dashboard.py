#!/usr/bin/env python3

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from ui.web_backend import app
import uvicorn


def main():
    parser = argparse.ArgumentParser(description='Run Cerebrum dashboard')
    parser.add_argument('--slm-model', type=str, help='Path to SLM model (or Hugging Face model ID)')
    parser.add_argument('--slm-checkpoint', type=str, help='Path to fine-tuned SLM checkpoint (Neuron-compiled or standard)')
    parser.add_argument('--use-neuron', action='store_true', help='Use AWS Neuron (Inferentia/Trainium) for inference. REQUIRED on Trainium/Inferentia hardware.')
    parser.add_argument('--auto-detect-neuron', action='store_true', help='Auto-detect Neuron hardware and use it if available')
    parser.add_argument('--num-cores', type=int, default=2, help='Number of NeuronCores to use (for Neuron)')
    parser.add_argument('--batch-size', type=int, default=1, help='Batch size for inference (for Neuron)')
    parser.add_argument('--sequence-length', type=int, default=512, help='Max sequence length (for Neuron)')
    parser.add_argument('--host', default='0.0.0.0', help='Host to bind to')
    parser.add_argument('--port', type=int, default=8000, help='Port to bind to')
    parser.add_argument('--reload', action='store_true', help='Enable auto-reload for development')
    
    args = parser.parse_args()
    
    use_neuron = args.use_neuron
    if args.auto_detect_neuron and not args.use_neuron:
        try:
            import torch_neuronx
            use_neuron = True
            print("Detected Neuron hardware, enabling Neuron backend")
        except ImportError:
            use_neuron = False
            print("No Neuron hardware detected, using CPU/CUDA")
    
    from ui.web_backend import slm_reasoner
    if args.slm_model or args.slm_checkpoint:
        from reasoning.slm_reasoner import SLMReasoner
        import ui.web_backend as web_backend_module
        web_backend_module.slm_reasoner = SLMReasoner(
            model_path=args.slm_model,
            checkpoint_path=args.slm_checkpoint,
            use_neuron=use_neuron,
            num_cores=args.num_cores,
            batch_size=args.batch_size,
            sequence_length=args.sequence_length,
        )
        backend = "Neuron" if use_neuron else "CPU/CUDA"
        print(f"SLM reasoning enabled ({backend})")
    else:
        print(f"SLM reasoning disabled (use --slm-model or --slm-checkpoint to enable)")
    
    print("\n" + "="*60)
    print("Cerebrum Dashboard")
    print("="*60)
    if args.slm_model or args.slm_checkpoint:
        print(f"SLM Model: {args.slm_checkpoint or args.slm_model}")
        if use_neuron:
            print(f"  Backend: AWS Neuron")
            print(f"  Cores: {args.num_cores}")
            print(f"  Batch Size: {args.batch_size}")
            print(f"  Sequence Length: {args.sequence_length}")
        else:
            print(f"  Backend: Standard PyTorch (CPU/CUDA)")
    print(f"Server: http://{args.host}:{args.port}")
    print("="*60 + "\n")
    
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level="info",
        reload=args.reload,
    )


if __name__ == '__main__':
    main()
