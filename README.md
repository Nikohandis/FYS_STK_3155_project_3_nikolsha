# FYS_STK_3155_project_3_nikolsha

# !!! IMPORTANT !!!
## THE DEADLINE for this project has been extended to Desember 18.

# TORCH and CUDA implementation used in project:
For torch with CUDA implementation for GPU compute, 
go to https://pytorch.org/get-started/locally/ and
install the correct CUDA-enabled PyTorch build

Cuda toolkit download used in this project:
https://developer.nvidia.com/cuda-downloads?target_os=Windows&target_arch=x86_64&target_version=11&target_type=exe_local

Choose a CUDA-enabled build only if using a compatible NVIDIA GPU; a CUDA toolkit is not needed for CPU-only use.

## GPU/CPU used in project: 
Graphical Processing Unit: NVIDIA RTX 5070ti (16 GB VRAM) - training and visualization, as well as calculating training data
takes considerably longer using CPU only. GPU utilization is very much reccomended to reproduce results in reasonable
time.

Processor: Intel(R) Core(TM) Ultra 7 265KF, 3900 Mhz, 20 Core(s), 20 Logical Processor(s)

# Python dependencies

## Dependencies:

- PyTorch (`torch`)
- NumPy (`numpy`)
- Matplotlib (`matplotlib`)
- scikit-learn (`scikit-learn`)
- Python standard library modules (`time`, `os`, `sys`, and `pathlib`; included with Python)
- Local `mandelbrot.py` module (used by the training scripts; no separate installation required)

Install the non-PyTorch dependencies with:

```bash
python -m pip install numpy matplotlib scikit-learn
```

# LLM use declaration

## Complete this declaration for the project:

- **LLM or tool used:** [Name, provider, and version]
- **Purpose and files/tasks assisted:** [Describe the assistance and affected files]
- **Generated or modified content:** [Describe the code, text, or other content]
- **Human review and validation:** [Describe what was reviewed and how it was tested]
- **Date(s) of use:** [Date or date range]
- **Prompt summary:** [Briefly summarize the prompts, or write "Not applicable"]
