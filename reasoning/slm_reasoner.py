from typing import Dict, Any, Optional
import torch
import os
import subprocess
from transformers import AutoTokenizer


class SLMReasoner:
    
    def __init__(
        self, 
        model_path: Optional[str] = None, 
        checkpoint_path: Optional[str] = None, 
        device: str = "cuda",
        use_neuron: bool = False,
        num_cores: int = 2,
        batch_size: int = 1,
        sequence_length: int = 512,
    ):
        self.device = device if torch.cuda.is_available() else "cpu"
        self.model = None
        self.tokenizer = None
        self.model_path = model_path
        self.checkpoint_path = checkpoint_path
        self.use_neuron = use_neuron
        self.num_cores = num_cores
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        
        if model_path or checkpoint_path:
            self._load_model()
    
    def _load_model(self):
        try:
            if self.use_neuron:
                self._load_neuron_model()
            else:
                self._load_standard_model()
            
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            if hasattr(self.model, 'eval'):
                self.model.eval()
            
            backend = "Neuron" if self.use_neuron else self.device
            print(f"SLM model loaded successfully on {backend}\n")
        except Exception as e:
            print(f"Warning: Could not load SLM model: {e}")
            import traceback
            traceback.print_exc()
            print(f"Will use mock reasoning instead\n")
            self.model = None
            self.tokenizer = None
    
    def _load_neuron_model(self):
        try:
            from optimum.neuron import NeuronModelForCausalLM
        except ImportError:
            raise ImportError(
                "optimum-neuron not installed. Install with: pip install optimum[neuron]"
            )
        
        try:
            import torch_neuronx
        except ImportError:
            print("Warning: torch_neuronx not found. Make sure you're running on Trainium/Inferentia hardware.")
        
        model_path = self.checkpoint_path or self.model_path or "Qwen/Qwen3-1.7B"
        
        print(f"Loading model from {model_path}...")
        
        try:
            self.model = NeuronModelForCausalLM.from_pretrained(
                model_path,
                export=False,
            )
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            print("Successfully loaded Neuron model (from cache or pre-compiled)")
            return
        except Exception as e:
            print(f"Model not found in cache: {e}")
            print(f"Compiling {model_path} for Neuron (this may take 5-10 minutes)...")
            print(f"  num_cores: {self.num_cores}")
            print(f"  batch_size: {self.batch_size}")
            print(f"  sequence_length: {self.sequence_length}")
            print("  This is a one-time compilation. Please be patient...")
            
            model_safe_name = model_path.replace("/", "--").replace(":", "-")
            cache_base = os.path.expanduser("~/.cache/neuron_models")
            os.makedirs(cache_base, exist_ok=True)
            output_dir = os.path.join(
                cache_base, 
                f"{model_safe_name}_cores{self.num_cores}_bs{self.batch_size}_seq{self.sequence_length}"
            )
            
            if os.path.exists(output_dir) and os.path.exists(os.path.join(output_dir, "neuron_config.json")):
                print(f"Found existing compiled model at {output_dir}")
                print("Loading from cache...")
                self.model = NeuronModelForCausalLM.from_pretrained(output_dir)
                self.tokenizer = AutoTokenizer.from_pretrained(output_dir)
                print("Successfully loaded cached compiled model")
                return
            
            cmd = [
                "optimum-cli",
                "export",
                "neuron",
                "--model", model_path,
                "--task", "text-generation",
                "--sequence_length", str(self.sequence_length),
                "--batch_size", str(self.batch_size),
                "--num_cores", str(self.num_cores),
                output_dir
            ]
            
            print(f"Running: {' '.join(cmd)}")
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode != 0:
                raise RuntimeError(
                    f"Model compilation failed:\n"
                    f"stdout: {result.stdout}\n"
                    f"stderr: {result.stderr}"
                )
            
            print("Compilation successful! Loading compiled model...")
            self.model = NeuronModelForCausalLM.from_pretrained(output_dir)
            self.tokenizer = AutoTokenizer.from_pretrained(output_dir)
            print("Model compilation and loading completed successfully!")
    
    def _load_standard_model(self):
        from transformers import AutoModelForCausalLM
        
        if self.checkpoint_path:
            print(f"Loading fine-tuned model from {self.checkpoint_path}...")
            self.model = AutoModelForCausalLM.from_pretrained(
                self.checkpoint_path,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None,
            )
            self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint_path)
        elif self.model_path:
            print(f"Loading model from {self.model_path}...")
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None,
            )
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        else:
            print("Loading base TinyLlama model from Hugging Face...")
            model_id = "Qwen/Qwen3-1.7B"
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None,
            )
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
    
    def generate_reasoning(self, metrics: Dict[str, Any], episode_context: Optional[Dict[str, Any]] = None) -> str:
        if self.model is None or self.tokenizer is None:
            return self._mock_reasoning(metrics)
        
        try:
            step = metrics.get('step', 0)
            reward = metrics.get('reward', 0.0)
            cumulative_reward = metrics.get('cumulative_reward', 0.0)
            distance = metrics.get('distance_to_goal', 0.0)
            total_steps = episode_context.get('total_steps', 0) if episode_context else metrics.get('total_steps', 0)
            success = episode_context.get('success', False) if episode_context else metrics.get('success', False)
            episode_id = episode_context.get('episode_id', 'unknown') if episode_context else 'unknown'
            
            progress_pct = (step / total_steps * 100) if total_steps > 0 else 0
            
            prompt = f"""<|system|>
                You are an AI agent performance analyst. Analyze RL agent behavior based on metrics.
                
                Current Step Metrics:
                - Step: {step}/{total_steps} ({progress_pct:.1f}% complete)
                - Reward: {reward:.4f}
                - Cumulative Reward: {cumulative_reward:.4f}
                - Distance to Goal: {distance:.2f}
                
                Episode Context:
                - Total Steps: {total_steps}
                - Success: {success}
                - Episode ID: {episode_id}
                
                Provide a brief analysis (2-3 sentences) of:
                1. How well the agent is performing
                2. What the agent seems to be doing
                3. Any issues or improvements needed
                </s>
                <|user|>
                Analyze the agent's current performance.
                </s>
                <|assistant|>
            """
            
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=150,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            
            generated_text = self.tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
            return generated_text.strip()
        
        except Exception as e:
            print(f"Error generating SLM reasoning: {e}")
            import traceback
            traceback.print_exc()
            return self._mock_reasoning(metrics)
    
    def _mock_reasoning(self, metrics: Dict[str, Any]) -> str:
        step = metrics.get('step', 0)
        reward = metrics.get('reward', 0)
        distance = metrics.get('distance_to_goal', 0)
        
        if distance > 100:
            return f"Agent is far from goal (distance: {distance:.2f}). The agent needs to move closer to the target position to succeed."
        elif reward > 0:
            return f"Agent is making progress (reward: {reward:.4f}). Current distance to goal: {distance:.2f}."
        else:
            return f"Agent at step {step}. Distance to goal: {distance:.2f}. Monitoring performance..."

