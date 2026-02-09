# Streamlit Dashboard Guide

## Quick Start

### Run Locally (Development)
```bash
streamlit run streamlit_app.py
```

Opens at: `http://localhost:8501`

### Run with Docker Compose
```bash
docker-compose up
```

- **API**: `http://localhost:8000` (FastAPI)
- **Dashboard**: `http://localhost:8501` (Streamlit)

### Configuration

**In the sidebar, you can:**
- ✅ Toggle "Use real LLM (OpenAI)" to use your API key
- 📝 Customize the question sent to the LLM

**Set API key for live LLM:**
```bash
export OPENAI_API_KEY="sk-..."
docker-compose up
```

---

## Features

### 1. **Image Upload**
- Upload JPG, PNG, or JPEG
- Displays the uploaded image
- Vision model analyzes for leaf diseases

### 2. **Sensor Input**
- **Soil Moisture**: 0–100% (default: 30%)
- **Humidity**: 0–100% (default: 55%)
- **Temperature**: -10–60°C (default: 22°C)
- **Light**: 0–100,000 lux (default: 5000)

### 3. **Analysis Pipeline**
Shows real-time status:
- 🔍 Vision analysis (disease detection + image quality)
- 📊 Sensor analysis (stress level + risk type)
- 🔗 Data fusion (agreement scoring)
- 🤖 LLM reasoning (plant status + recommendations)
- 📋 Action plan generation (priority-ranked actions)

### 4. **Results Visualization**

#### Vision Results
- Detected diseases (name + confidence)
- Image quality rating
- Inference time

#### Sensor Results
- Stress level (0–100%)
- Risk type (drought, fungal, heat, etc.)
- Input sensor recap (soil, humidity, temp, light)

#### LLM Analysis
- **Plant Status**: Overall health assessment
- **Confidence**: High 🟢 / Medium 🟡 / Low 🔴
- **Summary**: Data interpretation
- **Reasoning**: Explanation of assessment

#### Recommended Actions
- **Priority indicators** 🔴 High, 🟡 Medium, 🟢 Low
- **Action description**: What to do
- **Next steps**: Follow-up monitoring or data collection needed

### 5. **Raw Output**
Expandable JSON view of LLM response for debugging/integration

---

## Usage Example

1. **Upload** a plant photo
2. **Enter sensor readings** (or use defaults)
3. **Review the question** (customize if needed)
4. **Click "Analyze Plant Health"**
5. **View results** in expandable sections
6. **Take action** based on recommendations

---

## Notes

- **Mock LLM (default)**: Returns generic plant health advice (offline, instant)
- **Real LLM (OpenAI)**: Provides tailored analysis based on your image + sensors (requires API key, ~1–3s delay)
- **Privacy**: Images are processed locally; only sent to OpenAI if you toggle "Use real LLM"
- **History**: Results are cached in this session; refresh to start fresh

---

## Troubleshooting

**Issue:** "ModuleNotFoundError: No module named 'vision'"
- **Solution**: Run from repo root: `cd noggers && streamlit run streamlit_app.py`

**Issue:** Image upload doesn't work
- **Solution**: Check file format (JPG, PNG supported); file size should be < 100MB

**Issue:** LLM returns error
- **Solution**: If using OpenAI, check API key is set and has credits

**Issue:** Streamlit shows "Cannot import st"
- **Solution**: Install Streamlit: `pip install streamlit`

---

## Architecture

```
Streamlit Dashboard (Frontend)
        ↓
  [Image Upload]  [Sensor Inputs]  [Question]
        ↓              ↓                ↓
   Vision Predictor   Risk Rules    LLM Engine
        ↓              ↓                ↓
    [Detections]  [Stress Level]  [JSON Output]
        ↓              ↓                ↓
   ┌──────────────────────────────────┐
   │  Fusion (agreement scoring)      │
   └──────────────────────────────────┘
        ↓
   Action Adapter
        ↓
   [Priority Actions + Followups]
        ↓
   Display in Streamlit UI
```

---

## Performance

Typical analysis times:
- **Mock LLM (offline)**: ~500ms total
- **Real LLM (OpenAI)**: ~2–4 seconds (includes API latency)

Most time is spent on:
1. Vision inference (~300ms)
2. LLM API call (~1–3s if live)
3. Data fusion/processing (~10ms)

---

## Advanced: Deployment to Cloud

### Streamlit Cloud (Free)
1. Push code to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Select your repo
4. Add `OPENAI_API_KEY` as a secret in app settings

### Heroku / Railway / Fly.io
Use the provided `Dockerfile`:
```bash
docker build -t plant-care:latest .
docker push registry.example.com/plant-care:latest
# Deploy as container
```

---

## Next Steps

- [ ] Add image history/gallery
- [ ] Store results in database for time-series analysis
- [ ] Add user feedback loop to improve LLM prompts
- [ ] Multi-plant comparison dashboard
- [ ] Export reports (PDF/CSV)
