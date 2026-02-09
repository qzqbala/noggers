"""Streamlit web interface for plant health assessment."""
import streamlit as st
import json
from pathlib import Path
from PIL import Image
import io

# Ensure repo root on path
import sys
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vision.inference.predictor import Predictor
from sensors.analysis.rules import evaluate_risk
from common.fusion import fuse_context
from nlp_llm.get_client import get_client
from nlp_llm.engine import LLMQAEngine
from nlp_llm.adapter import map_llm_output_to_actions

# Page config
st.set_page_config(
    page_title="Plant Health Assistant",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main { max-width: 1400px; }
    .stMetric { background-color: #f0f2f6; padding: 10px; border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown("# 🌿 Plant Health Assessment System")
st.markdown("**Combining Vision, Sensors, and AI to assess plant health**")

# Initialize session state
if "prediction_done" not in st.session_state:
    st.session_state.prediction_done = False
if "last_result" not in st.session_state:
    st.session_state.last_result = None

# Sidebar for configuration
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    use_live_llm = st.checkbox("Use real LLM (OpenAI)", value=False, help="Requires OPENAI_API_KEY env var")
    user_question = st.text_area(
        "Question for LLM",
        value="Given the image and sensor data, is the plant at risk and what should I do?",
        height=80
    )

# Main layout
col1, col2 = st.columns([1, 1], gap="medium")

with col1:
    st.markdown("### 📸 Image Input")
    image_file = st.file_uploader("Upload plant image", type=["jpg", "jpeg", "png"])
    
    if image_file:
        img = Image.open(image_file)
        st.image(img, use_column_width=True, caption="Uploaded plant image")

with col2:
    st.markdown("### 📊 Sensor Readings")
    
    col_a, col_b = st.columns(2)
    with col_a:
        soil_moisture = st.number_input("Soil moisture (%)", min_value=0.0, max_value=100.0, value=30.0, step=0.5)
        humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=55.0, step=0.5)
    
    with col_b:
        temperature = st.number_input("Temperature (°C)", min_value=-10.0, max_value=60.0, value=22.0, step=0.5)
        light_lux = st.number_input("Light (lux)", min_value=0, max_value=100000, value=5000, step=100)
    
    sensor_reading = {
        "soil_moisture": soil_moisture,
        "humidity": humidity,
        "air_temperature": temperature,
        "light_lux": float(light_lux),
    }

# Analyze button
st.markdown("---")
if st.button("🔍 Analyze Plant Health", use_container_width=True, type="primary"):
    if not image_file:
        st.error("❌ Please upload an image first")
    else:
        with st.spinner("Running analysis..."):
            try:
                # 1. Vision inference
                with st.status("🔍 Vision analysis...", expanded=False) as status_vision:
                    predictor = Predictor()
                    img = Image.open(image_file).convert("RGB")
                    vision_out = predictor.predict_single(img)
                    status_vision.update(label="✅ Vision analysis complete", state="complete")
                
                # 2. Sensor analysis
                with st.status("📊 Sensor analysis...", expanded=False) as status_sensors:
                    sensor_risk = evaluate_risk(sensor_reading)
                    status_sensors.update(label="✅ Sensor analysis complete", state="complete")
                
                # 3. Fusion
                with st.status("🔗 Fusing data...", expanded=False) as status_fusion:
                    plant_context = {
                        "vision": vision_out,
                        "sensors": sensor_risk,
                        "explanation": "Automated assessment via Streamlit dashboard",
                        "agreement": None,
                    }
                    status_fusion.update(label="✅ Data fusion complete", state="complete")
                
                # 4. LLM analysis
                with st.status("🤖 LLM reasoning...", expanded=False) as status_llm:
                    client = get_client() if use_live_llm else None
                    if client is None:
                        from nlp_llm.mock_client import MockClient
                        client = MockClient()
                    
                    engine = LLMQAEngine(client=client)
                    llm_answer = engine.answer(plant_context, user_question)
                    
                    try:
                        parsed_llm = json.loads(llm_answer)
                    except json.JSONDecodeError:
                        parsed_llm = {"error": "Failed to parse LLM output"}
                    
                    status_llm.update(label="✅ LLM analysis complete", state="complete")
                
                # 5. Action adapter
                with st.status("📋 Generating action plan...", expanded=False) as status_actions:
                    if "error" not in parsed_llm:
                        action_plan = map_llm_output_to_actions(parsed_llm)
                    else:
                        action_plan = {"actions": []}
                    status_actions.update(label="✅ Action plan ready", state="complete")
                
                # Store result
                st.session_state.last_result = {
                    "vision": vision_out,
                    "sensors": sensor_risk,
                    "context": plant_context,
                    "llm_output": parsed_llm,
                    "action_plan": action_plan,
                }
                st.session_state.prediction_done = True
                
            except Exception as e:
                st.error(f"❌ Analysis failed: {str(e)}")
                st.session_state.prediction_done = False

# Display results
if st.session_state.prediction_done and st.session_state.last_result:
    result = st.session_state.last_result
    
    st.markdown("---")
    st.markdown("## 📈 Analysis Results")
    
    # ============= Vision Results =============
    with st.expander("👁️ Vision Analysis", expanded=True):
        vision = result["vision"]
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Detections", len(vision.get("detections", [])))
        with col2:
            st.metric("Image Quality", vision.get("image_quality", {}).get("level", "unknown").title())
        with col3:
            st.metric("Inference Time", f"{vision.get('inference_time_s', 0):.3f}s")
        
        if vision.get("detections"):
            st.markdown("**Detected Diseases:**")
            for det in vision["detections"]:
                disease = det.get("disease", "Unknown")
                confidence = det.get("confidence", 0)
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.write(f"• {disease}")
                with col2:
                    st.metric("Confidence", f"{confidence:.1%}", label_visibility="collapsed")
        else:
            st.info("✅ No diseases detected")
    
    # ============= Sensor Results =============
    with st.expander("📊 Sensor Analysis", expanded=True):
        sensors = result["sensors"]
        
        col1, col2, col3 = st.columns(3)
        with col1:
            stress_level = sensors.get("stress_level", 0)
            st.metric("Stress Level", f"{stress_level:.0%}")
        with col2:
            st.metric("Risk Type", sensors.get("risk_type", "unknown").replace("_", " ").title())
        with col3:
            st.metric("Timestamp", sensors.get("timestamp", "N/A")[:10])
        
        st.markdown(f"**Analysis:** {sensors.get('explanation', 'No explanation available')}")
        
        # Sensor input recap
        st.markdown("**Input Readings:**")
        sensor_cols = st.columns(4)
        with sensor_cols[0]:
            st.metric("Soil Moisture", f"{sensor_reading['soil_moisture']:.1f}%")
        with sensor_cols[1]:
            st.metric("Humidity", f"{sensor_reading['humidity']:.1f}%")
        with sensor_cols[2]:
            st.metric("Temperature", f"{sensor_reading['air_temperature']:.1f}°C")
        with sensor_cols[3]:
            st.metric("Light", f"{sensor_reading['light_lux']:.0f} lux")
    
    # ============= LLM Output =============
    with st.expander("🤖 LLM Analysis", expanded=True):
        llm = result["llm_output"]
        
        if "error" in llm:
            st.error(f"LLM Error: {llm['error']}")
        else:
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"**Plant Status:** {llm.get('plant_status', 'Unknown')}")
            with col2:
                confidence = llm.get('confidence_level', 'unknown').upper()
                color = {"HIGH": "🟢", "MEDIUM": "🟡", "LOW": "🔴"}.get(confidence, "⚪")
                st.markdown(f"**Confidence:** {color} {confidence}")
            
            st.markdown(f"**Summary:** {llm.get('data_summary', 'No summary')}")
            st.markdown(f"**Reasoning:** {llm.get('explanation', 'No explanation')}")
    
    # ============= Action Plan =============
    with st.expander("📋 Recommended Actions", expanded=True):
        action_plan = result["action_plan"]
        
        if action_plan.get("actions"):
            st.markdown(f"**Status:** {action_plan.get('plant_status', 'Unknown')}")
            
            for i, action in enumerate(action_plan["actions"], 1):
                # Priority badge color
                priority = action.get("priority", "medium").upper()
                priority_colors = {"HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🟢"}
                badge = priority_colors.get(priority, "⚪")
                
                col1, col2, col3 = st.columns([0.1, 2, 0.5])
                with col1:
                    st.markdown(badge)
                with col2:
                    st.markdown(f"**{i}. {action.get('description', 'No description')}**")
                with col3:
                    st.caption(f"{priority}")
            
            if action_plan.get("followups"):
                st.markdown("**Next Steps:**")
                for followup in action_plan["followups"]:
                    st.info(f"ℹ️ {followup}")
        else:
            st.info("No specific actions recommended at this time.")
    
    # ============= Raw JSON =============
    with st.expander("📄 Raw Output (JSON)", expanded=False):
        st.json(result["llm_output"])

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; font-size: 0.9em;">
    🌿 Plant Health Assistant | Vision + Sensors + LLM | <a href="https://github.com/yourusername/noggers">GitHub</a>
</div>
""", unsafe_allow_html=True)
