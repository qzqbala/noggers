# Plant Care Vision + Sensors + LLM System

A production-ready multimodal plant health assessment system combining computer vision, sensor analytics, and large language models to provide evidence-based plant care guidance.

## Overview

This system integrates three complementary data sources to assess plant health:

1. **Vision Module**: CNN-based leaf disease detection with uncertainty quantification
2. **Sensors Module**: Environmental stress analysis (drought, temperature, humidity, light)
3. **LLM Module**: Structured reasoning over vision + sensor data with JSON-validated outputs

The system is designed to:
- **Prevent hallucination**: Only base recommendations on provided data
- **Quantify uncertainty**: Report confidence levels and data agreement
- **Be transparent**: Explain reasoning for each recommendation
- **Operate offline or with real LLM**: Mock client for testing, pluggable real API (OpenAI)

---

## Quick Start

### Local Setup (Python)

**Prerequisites:**
- Python 3.10+ 
- `pip` or `conda`

**Install:**
```bash
# Clone/navigate to repo
cd noggers

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # or: venv\Scripts\activate (Windows)

# Install dependencies
pip install -r requirements.txt
```

**Run smoke test:**
```bash
python run_smoke_test.py
```

**Run interactive QA (mock LLM, offline):**
```bash
python run_realistic_qa.py
```

**Run with real LLM (OpenAI):**
```bash
# Set API key
export OPENAI_API_KEY="sk-your-key-here"  # or: $env:OPENAI_API_KEY = "sk-..." (Windows PowerShell)

# Run with --live flag
python run_realistic_qa.py --live
```

---

## Docker & Containerization

### Build image:
```bash
docker build -t plant-care:latest .
```

### Run FastAPI server in container:
```bash
# With mock LLM (default)
docker run -p 8000:8000 plant-care:latest

# With real LLM (set env var)
docker run -p 8000:8000 -e OPENAI_API_KEY="sk-..." plant-care:latest
```

### Using docker-compose:
```bash
# Start API server
docker-compose up -d

# View logs
docker-compose logs -f api

# Stop
docker-compose down
```

---

## API Endpoints

The FastAPI server runs on `http://localhost:8000` and provides:

### GET `/health`
Health check.
```bash
curl http://localhost:8000/health
```

### POST `/predict`
Perform vision inference on an image.
```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@image.jpg"
```

**Response:**
```json
{
  "detections": [
    {"disease": "powdery_mildew", "confidence": 0.85}
  ],
  "model_uncertainty": 0.15,
  "image_quality": {"level": "good", "confidence": 0.9},
  "inference_time_s": 0.3
}
```

### POST `/qa`
Comprehensive plant assessment combining vision + sensors + LLM.
```bash
curl -X POST "http://localhost:8000/qa?question=Is+the+plant+at+risk?" \
  -F "file=@image.jpg" \
  -F "sensors_json={\"soil_moisture\": 20, \"humidity\": 55, \"air_temperature\": 25, \"light_lux\": 5000}"
```

**Response:**
```json
{
  "plant_context": {
    "vision": {...},
    "sensors": {...},
    "explanation": "...",
    "agreement_score": 0.8
  },
  "llm_answer": "{\"plant_status\": \"At risk\", \"recommended_actions\": [...], \"confidence_level\": \"high\", ...}",
  "action_plan": {
    "plant_status": "At risk due to drought stress",
    "summary": "...",
    "actions": [
      {"description": "Increase irrigation", "priority": "high", "confidence": "high"},
      ...
    ],
    "followups": [],
    "raw": {...}
  }
}
```

---

## Architecture

### Folder Structure

```
noggers/
├── vision/
│   ├── config.py                 # Vision config (model, paths, inference params)
│   ├── models/
│   │   ├── model.py              # PlantDiseaseModel (backbone + head)
│   │   ├── backbones/cnn_backbone.py
│   │   └── heads/multilabel_head.py
│   ├── inference/
│   │   ├── preprocess.py         # ImagePreprocessor
│   │   ├── postprocess.py        # OutputPostprocessor
│   │   ├── quality_assessor.py   # ImageQualityAssessor
│   │   └── predictor.py          # End-to-end predictor
│   ├── training/
│   │   ├── dataset.py            # PlantDiseaseDataset
│   │   ├── train.py
│   │   ├── metrics.py
│   │   └── losses.py
│   ├── api/
│   │   └── server.py             # FastAPI /predict, /qa endpoints
│   ├── tools/
│   │   └── cli_predict.py        # CLI interface
│   └── data/
│       ├── raw/                  # Input images
│       └── splits/               # Train/val/test splits
│
├── sensors/
│   ├── analysis/
│   │   ├── rules.py              # evaluate_risk() → PlantState
│   │   └── state.py
│   ├── simulators/
│   │   └── simulator.py          # Mock sensor readings
│   └── test_sim.py
│
├── nlp_llm/
│   ├── schemas.py                # Pydantic LLMOutput
│   ├── engine.py                 # LLMQAEngine (prompt builder + JSON extraction)
│   ├── mock_client.py            # MockClient for offline testing
│   ├── openai_client.py          # OpenAI API wrapper
│   ├── get_client.py             # Client selector (real or mock)
│   ├── adapter.py                # map_llm_output_to_actions()
│   ├── prompts/
│   │   ├── system.txt
│   │   ├── policy.txt
│   │   ├── reasoning.txt
│   │   ├── context.txt
│   │   ├── output.txt
│   │   └── examples/             # JSON examples for prompt validation
│   └── test_cases.py
│
├── common/
│   ├── schemas.py                # Pydantic models (VisionOutput, PlantState, PlantContext)
│   └── fusion.py                 # fuse_context() → PlantContext
│
├── tests/                        # pytest test suite
│   ├── test_adapter.py
│   ├── test_fusion.py
│   ├── test_engine.py
│   ├── test_api.py
│   └── conftest.py
│
├── run_smoke_test.py             # Quick inference test
├── run_realistic_qa.py           # Full pipeline (image + sensors + LLM)
├── requirements.txt              # Python dependencies
├── Dockerfile                    # Multi-stage container image
├── docker-compose.yml            # Compose config (API + optional QA runner)
├── .github/workflows/ci.yml      # GitHub Actions CI/CD
└── README.md                     # This file
```

### Data Flow

```
Image + Sensors + Question
        ↓
   Vision Inference (CNN)        Sensor Analysis (rules)
        ↓                                ↓
    Detections                    Stress level, Risk type
   Image quality                 Explanation
        ↓                                ↓
   ┌─────────────────────────────────────┐
   │      Fusion (agreement score)       │
   │      Agreement: 0.0–1.0             │
   └─────────────────────────────────────┘
        ↓
   LLM Engine (with prompt context)
        ↓
   JSON Response (LLMOutput schema)
   - plant_status
   - recommended_actions
   - confidence_level
   - reason
        ↓
   Action Adapter (priority + followups)
        ↓
   Structured Action Plan (to user/downstream)
```

---

## Configuration

### Environment Variables

Set these to customize behavior:

**For real LLM:**
```bash
export OPENAI_API_KEY="sk-..."        # Your OpenAI API key
export LLM_PROVIDER="openai"          # (optional, defaults to "auto")
export LLM_MODEL="gpt-4"              # (optional, defaults to "gpt-4")
```

**For local development:**
Create a `.env` file in repo root:
```
OPENAI_API_KEY=sk-your-key-here
LLM_PROVIDER=openai
```

The system auto-loads `.env` when present.

### Vision Config

Edit [vision/config.py](vision/config.py) for model and inference parameters:
```python
@dataclass
class ImageConfig:
    height: int = 224
    width: int = 224
    channels: int = 3
    normalize_mean: tuple = (0.485, 0.456, 0.406)
    normalize_std: tuple = (0.229, 0.224, 0.225)

@dataclass
class ModelConfig:
    num_classes: int = 10
    dropout: float = 0.3
    use_batch_norm: bool = True
```

---

## Running Tests

**Install test dependencies:**
```bash
pip install pytest pytest-cov
```

**Run all tests:**
```bash
pytest tests/ -v
```

**Run with coverage:**
```bash
pytest tests/ --cov=vision --cov=sensors --cov=nlp_llm --cov=common
```

**Run specific test:**
```bash
pytest tests/test_adapter.py -v
```

**Test modules:**
- `test_adapter.py`: LLM output → action plan mapping
- `test_fusion.py`: Vision + sensor fusion logic
- `test_engine.py`: LLM prompt building and JSON parsing
- `test_api.py`: FastAPI endpoint integration

---

## Example Workflows

### 1. Local Interactive Testing

```bash
# Terminal 1: Start API server
python -m uvicorn vision.api.server:app --reload

# Terminal 2: Run QA (calls /qa endpoint internally)
python run_realistic_qa.py --live
```

### 2. Batch Processing (CLI)

```bash
# Single image inference
python vision/tools/cli_predict.py image.jpg

# Full QA pipeline
python run_realistic_qa.py < sensors.json
```

### 3. Production Deployment (Docker)

```bash
# Build and run
docker build -t plant-care:latest .
docker run -p 8000:8000 \
  -e OPENAI_API_KEY="sk-..." \
  plant-care:latest

# Access API
curl -X POST http://localhost:8000/qa \
  -F "file=@plant.jpg" \
  -F "sensors_json={...}"
```

---

## Key Design Principles

1. **Schema-First**: All data flows through Pydantic models (VisionOutput, PlantState, LLMOutput) for type safety and validation.

2. **Pluggable LLM**: MockClient for testing, OpenAIClient for production. Easy to add more providers.

3. **No Hallucination**: Prompts explicitly forbid inventing data. LLM outputs validated against schema.

4. **Quantified Uncertainty**: Image quality, model uncertainty, and confidence levels reported at each stage.

5. **Explainable**: Every recommendation includes a reason and is grounded in provided data.

6. **Modular Testing**: Each component (vision, sensors, fusion, LLM) has standalone tests; integration tests verify the full pipeline.

---

## Troubleshooting

### Issue: Vision model fails to load checkpoint
**Solution:** The predictor will initialize with random weights and warn you. Provide a compatible checkpoint or train a new one.

```bash
python vision/training/train.py --data-dir vision/data/raw --epochs 10
```

### Issue: LLM responses are malformed JSON
**Solution:** The engine includes a fallback parser and validator. Check `nlp_llm/engine.py:extract_json()` for the exact format expected. If still failing, the error will be logged and a mock response generated.

### Issue: API times out on slow networks
**Solution:** Increase the timeout in `vision/api/server.py` or run inference locally before making API calls.

### Issue: Docker build fails on Windows
**Solution:** Ensure line endings are LF, not CRLF:
```bash
git config --global core.autocrlf input
```

---

## Performance & Benchmarks

Typical inference times (on CPU):

| Component | Time (ms) |
|-----------|-----------|
| Image preprocessing | 10–20 |
| Vision model inference | 200–500 |
| Image quality assessment | 5–10 |
| Sensor risk evaluation | 1–2 |
| Fusion | 1–2 |
| LLM (mock) | 5–20 |
| LLM (GPT-4, with API latency) | 1000–3000 |

Total end-to-end: ~220–570ms (offline) or ~1200–3600ms (with real LLM).

---

## Contributing

1. Create a feature branch: `git checkout -b feature/my-feature`
2. Make changes and add tests: `pytest tests/`
3. Ensure CI passes: `.github/workflows/ci.yml` runs on push
4. Submit a pull request

---

## License

MIT License — See LICENSE file for details.

---

## Support & Feedback

- **Issues**: Open a GitHub issue with reproduction steps
- **Questions**: Check existing discussions or start a new one
- **Documentation**: See `nlp_llm/ARCHITECTURE.md` and `vision/README.md` for module-specific docs

---

## Next Steps

- [ ] Add support for multi-image comparisons (time-series health tracking)
- [ ] Implement a web UI dashboard (React + FastAPI)
- [ ] Add ML model retraining pipeline with user feedback
- [ ] Expand to other plants (currently focused on general crops)
- [ ] Add audit logging and user action tracking
