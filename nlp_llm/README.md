# LLM Plant Care Assessment System

An intelligent plant health assessment system combining **computer vision** and **sensor data** through LLM-based analysis. The system provides evidence-based plant care guidance with explicit uncertainty handling.

## Features

- **Vision + Sensor Fusion**: Interprets both image-based and sensor-based plant data
- **Data Agreement Analysis**: Calibrates confidence based on vision-sensor alignment
- **Safety-First Design**: Never diagnoses without evidence; acknowledges data gaps
- **Structured Output**: Consistent, actionable responses with confidence levels
- **Edge Case Handling**: Properly handles insufficient data, conflicting signals, and partial data

## Project Structure

```
nlp_llm/
├── client.py              # LLM API client wrapper
├── engine.py              # QA engine with prompt orchestration
├── test_llm.py            # Quick demo script
├── test_cases.py          # Comprehensive test suite
├── prompts/
│   ├── system.txt         # System role & data hierarchy
│   ├── policy.txt         # Response guidelines & constraints
│   ├── reasoning.txt      # Data fusion reasoning protocol
│   ├── context.txt        # Context structure template
│   ├── output.txt         # Output format specification
│   └── examples/          # Test cases with expected outputs
│       ├── healthy.json
│       ├── confirmed_risk.json
│       ├── vision_only.json
│       ├── sensors_only.json
│       ├── conflict.json
│       └── insufficient_data.json
├── .env.example           # Environment variables template
└── README.md              # This file
```

## How It Works

### Data Fusion Pipeline

The system processes plant data through a structured fusion pipeline:

```
Vision Data + Sensor Data → Agreement Assessment → Confidence Calibration → Actionable Response
```

### Confidence Levels

- **HIGH**: Vision + sensors agree (aligned assessment)
- **MEDIUM**: One data source available OR weak signals from both
- **LOW**: Conflicting signals OR insufficient critical data

### Example Scenarios

| Scenario | Vision | Sensors | Agreement | Confidence |
|----------|--------|---------|-----------|------------|
| Healthy plant | No issues | Normal | Yes | HIGH |
| Confirmed disease | Leaf spots detected | Fungal risk | Yes | HIGH |
| Visual uncertainty | Discoloration | No data | Unknown | LOW |
| Sensor alert | No symptoms | Drought stress | No | LOW |
| No data | None | None | No | Cannot assess |

## Setup

1. Clone or download this project
2. Copy `.env.example` to `.env` and add your API credentials:
   ```bash
   cp .env.example .env
   ```
3. Edit `.env` with your actual API key:
   ```
   OPENAI_API_KEY=your_actual_api_key_here
   LLM_MODEL=gpt-4
   ```

## Usage

### Basic Usage

```python
from engine import LLMQAEngine
from client import LLMClient
import os
from openai import OpenAI  # or your LLM library

# Initialize with your LLM API
api_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
engine = LLMQAEngine(LLMClient(api_client))

# Prepare plant context (from vision + sensors)
context = {
    "vision": {
        "detections": [
            {"disease": "fungal_leaf_spot", "confidence": 0.82}
        ],
        "image_quality": "ok"
    },
    "sensors": {
        "risk_type": "fungal",
        "stress_level": 0.7
    },
    "agreement": True,
    "explanation": "Visual symptoms and environmental conditions indicate fungal risk."
}

# Get assessment
response = engine.answer(context, "What is happening to my plant?")
print(response)
```

### Expected Output Format

```
**Plant status:**
The plant shows signs of stress consistent with fungal risk.

**Data summary:**
Vision detected fungal leaf spot (confidence: 0.82). Sensors indicate fungal risk with stress level 0.7. Data sources agree.

**Explanation:**
Visual symptoms were detected on the leaves and sensor data indicates conditions favorable for fungal development. Both vision and sensors indicate a concerning state.

**Recommended actions:**
- Reduce excess moisture around the plant.
- Improve air circulation.
- Monitor the plant for progression of symptoms.

**Confidence level:**
high
Reason: Both vision and sensors indicate fungal risk with strong agreement.
```

## Testing

### Run Quick Demo
```bash
python test_llm.py
```

### Run Comprehensive Test Suite
```bash
python test_cases.py
```

The test suite validates the system against all example scenarios:
- Healthy plants
- Confirmed disease (vision + sensors agree)
- Vision-only data
- Sensor-only data
- Conflicting vision/sensor data
- Insufficient data scenarios

## Prompt Architecture

The system uses a layered prompt architecture:

### 1. **system.txt** - Role & Data Hierarchy
Defines the assistant's role in data fusion and confidence calibration rules.

### 2. **reasoning.txt** - Data Fusion Protocol
Step-by-step protocol for analyzing vision, sensors, and their agreement.

### 3. **policy.txt** - Response Guidelines
Rules for evidence-based claims and actionable recommendations.

### 4. **context.txt** - Data Structure Template
Explains the format and meaning of input context.

### 5. **output.txt** - Response Format
Specifies exact output structure including data summary and confidence justification.

## Key Design Decisions

### Safety First
- Never diagnoses diseases without vision evidence
- Always acknowledges data limitations
- Explicitly states confidence levels
- Recommends data gathering when insufficient

### Evidence-Based
- All claims tied to vision detections or sensor readings
- Conflicts between data sources explicitly noted
- Reasoning transparent and auditable

### Uncertainty Aware
- Confidence calibrated by data agreement
- Missing data explicitly handled
- Low-confidence recommendations include monitoring/observation

## Security

⚠️ **NEVER commit `.env` or API keys to version control!**

- Always use `.env` files for sensitive credentials
- Add `.env` to `.gitignore`
- Use `.env.example` as a template
- Rotate compromised API keys immediately

## API Integration

To integrate with actual LLM APIs, update the client:

```python
# For OpenAI
from openai import OpenAI

class OpenAIClient:
    def __init__(self, api_key):
        self.client = OpenAI(api_key=api_key)
    
    def chat(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content
```

## Contributing

To improve the prompts:
1. Add test cases to `prompts/examples/`
2. Run `python test_cases.py` to validate
3. Update prompt files based on results
4. Document expected behavior in test cases

## License

[Add your license here]
