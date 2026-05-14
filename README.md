<div align="center">

# Dynamic Decision Learning: Test-Time Evolution for Abnormality Grounding in Rare Diseases

Jun Li · Mingxuan Liu · Jiazhen Pan · Che Liu · Wenjia Bai · Cosmin I. Bercea · Julia A. Schnabel

[![ICML 2026](https://img.shields.io/badge/Accepted%20at-ICML%202026-1f77b4)](https://icml.cc/)

### [Paper](https://arxiv.org/abs/2604.24972) | [PDF](https://arxiv.org/pdf/2604.24972) | [Website](https://lijunrio.github.io/DDL/)

</div>

This is the official repository for the paper [**_Dynamic Decision Learning: Test-Time Evolution for Abnormality Grounding in Rare Diseases_**](https://arxiv.org/abs/2604.24972) (DDL), accepted to **ICML 2026**. DDL enables frozen Large Vision-Language Models (LVLMs) to refine clinical abnormality grounding decisions at test time without supervised fine-tuning.

![Proposed Method](Figures/method.png)

DDL evolves prompt strategies and consolidates predictions under visual perturbations, improving localization quality while producing consensus-based reliability scores for model confidence.

## Quick Start

### Setup

#### 1. Clone repository

```bash
git clone git@github.com:LijunRio/DDL-Repo.git
cd DDL-Repo
```

#### 2. Build environment

```bash
python -m venv ddl
source ddl/bin/activate
pip install -r requirements.txt
```

If PDF processing is needed, make sure `poppler-utils` is available:

```bash
sudo apt install poppler-utils
```

#### 3. Configure the meta-optimizer

DDL uses an LLM, such as Gemini-3 Flash, as the meta-optimizer for prompt evolution. Edit `DAPE/dape_config.py`:

```python
'meta_llm_api_base': "https://openrouter.ai/api/v1",
'meta_llm_model': 'google/gemini-3-flash-preview',
'meta_llm_api_key': 'Your-API-Key',
```

### Running DDL

#### 1. Instruction optimization with DAPE

```bash
cd DAPE
bash dape_gen.sh
```

#### 2. Visual perturbation probing with V-PUP

```bash
cd ../VCV/V_PUP
bash run_vpup.sh
```

#### 3. Reference hybrid consensus

```bash
cd ../RHC
python RHC.py
```

#### 4. Evaluation

```bash
python run_evaluation.py
```

## Method

DDL consists of three components:

- **Dynamic Adaptive Prompt Evolution (DAPE)** performs LLM-driven evolutionary search over prompt distributions.
- **Visual Perturbation-based Uncertainty Probing (V-PUP)** measures prediction consistency across transformed visual inputs.
- **Reference Hybrid Consensus (RHC)** consolidates multi-view predictions to reduce outlier effects and improve grounding reliability.

## Project Structure

```text
DDL-Repo/
├── DAPE/                         # Dynamic Adaptive Prompt Evolution
│   ├── dape_config.py            # Global configuration
│   ├── dape_gen.py               # Prompt generation with mutation and crossover
│   ├── dape_gen.sh               # DAPE launch script
│   ├── run_dape.py               # Main optimization loop
│   ├── instructions/             # Prompt templates and variants
│   └── modules/                  # Evolutionary search components
│
├── VCV/                          # Visual Consensus Verification
│   ├── V_PUP/                    # Visual Perturbation-based Uncertainty Probing
│   │   ├── tta_augmentor.py      # Test-time augmentation strategies
│   │   └── vllm_batch_generator.py
│   └── RHC/                      # Reference Hybrid Consensus
│       ├── RHC.py                # Cross-view prediction fusion
│       └── run_evaluation.py     # Evaluation metrics
│
├── Figures/
│   └── method.png                # Method overview
├── requirements.txt
└── README.md
```

## Supported Models

- **Target LVLMs**: Qwen2.5-VL Instruct models, including 3B, 7B, 32B, and 72B variants.
- **Meta-optimizers**: OpenRouter-compatible API models or local vLLM-served models.

## Citation

If our work is useful for your research, please consider citing our paper:

```bibtex
@inproceedings{li2026dynamic,
  title     = {Dynamic Decision Learning: Test-Time Evolution for Abnormality Grounding in Rare Diseases},
  author    = {Li, Jun and Liu, Mingxuan and Pan, Jiazhen and Liu, Che and Bai, Wenjia and Bercea, Cosmin I. and Schnabel, Julia A.},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2026}
}
```

```bibtex
@article{li2026dynamic_arxiv,
  title   = {Dynamic Decision Learning: Test-Time Evolution for Abnormality Grounding in Rare Diseases},
  author  = {Li, Jun and Liu, Mingxuan and Pan, Jiazhen and Liu, Che and Bai, Wenjia and Bercea, Cosmin I. and Schnabel, Julia A.},
  journal = {arXiv preprint arXiv:2604.24972},
  year    = {2026}
}
```

## Acknowledgements

This project builds on open-source tools from the PyTorch, Transformers, vLLM, and broader vision-language model communities.
