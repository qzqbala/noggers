# Prompt Architecture Diagram

## Data Flow

```
┌─────────────────────────────────────────────────────────┐
│             PLANT DATA INPUTS                            │
├──────────────────────┬──────────────────────────────────┤
│   Computer Vision    │         Sensor Data              │
├──────────────────────┼──────────────────────────────────┤
│ • Leaf detections    │ • Environmental risk type        │
│ • Diseases detected  │ • Stress level (0.0 - 1.0)      │
│ • Confidence scores  │ • Risk categories:               │
│ • Image quality      │   - Fungal, Bacterial, Drought  │
│ • Symptoms present   │   - Excess moisture, Heat, etc.  │
└──────────────────────┴──────────────────────────────────┘
                            │
                            ▼
              ┌─────────────────────────┐
              │   DATA FUSION ENGINE    │
              │   (LLMQAEngine)         │
              └─────────────────────────┘
                            │
         ┌──────────────────┼──────────────────┐
         ▼                  ▼                  ▼
    ┌────────────┐  ┌────────────┐  ┌────────────┐
    │ System     │  │ Reasoning  │  │ Policy     │
    │ Prompt     │  │ Prompt     │  │ Prompt     │
    ├────────────┤  ├────────────┤  ├────────────┤
    │ Defines:   │  │ Step-by:   │  │ Enforces:  │
    │ • Role     │  │ • Analyze  │  │ • Evidence │
    │ • Data     │  │   vision   │  │ • Actions  │
    │   hierarchy│  │ • Analyze  │  │   scaled   │
    │ • Confidence   │   sensors  │  │   by conf. │
    │   rules    │  │ • Assess   │  │ • Forbids  │
    │            │  │   agreement│  │   invention│
    │            │  │ • Calibrate│  │            │
    │            │  │   confidence│ │            │
    └────────────┘  └────────────┘  └────────────┘
         │                │                │
         └────────────────┼────────────────┘
                          │
                    ┌─────▼──────┐
                    │ Context    │
                    │ Prompt     │
                    ├────────────┤
                    │ • Provides │
                    │   structure│
                    │ • Explains │
                    │   fields   │
                    │ • Guides   │
                    │   parsing  │
                    └────────────┘
                          │
      ┌───────────────────┼───────────────────┐
      │ ┌─────────────────▼──────────────────┐│
      │ │      COMBINED FULL PROMPT          ││
      │ │ (All 5 prompts merged into one)    ││
      │ │ • System instructions              ││
      │ │ • Policy guidelines                ││
      │ │ • Reasoning protocol               ││
      │ │ • Plant context (vision+sensors)   ││
      │ │ • User question                    ││
      │ │ • Output format requirements       ││
      │ └────────────────────────────────────┘│
      └──────────────────┬─────────────────────┘
                         │
                   ┌─────▼─────┐
                   │    LLM    │
                   │   Client  │
                   └─────┬─────┘
                         │
         ┌───────────────▼────────────────┐
         │  ╔═══════════════════════════╗ │
         │  ║ **Plant status:**         ║ │
         │  ║ [Assessment]              ║ │
         │  ║                           ║ │
         │  ║ **Data summary:**         ║ │
         │  ║ Vision: [findings]        ║ │
         │  ║ Sensors: [readings]       ║ │
         │  ║ Agreement: [yes/no]       ║ │
         │  ║                           ║ │
         │  ║ **Explanation:**          ║ │
         │  ║ [Evidence-based reason]   ║ │
         │  ║                           ║ │
         │  ║ **Recommended actions:**  ║ │
         │  ║ - [Action 1]              ║ │
         │  ║ - [Action 2]              ║ │
         │  ║                           ║ │
         │  ║ **Confidence level:**     ║ │
         │  ║ [Low/Med/High]            ║ │
         │  ║ Reason: [Justification]   ║ │
         │  ╚═══════════════════════════╝ │
         └─────────────┬──────────────────┘
                       │
                ┌──────▼───────┐
                │ USER RESULT  │
                │ Evidence-    │
                │ based plant  │
                │ assessment   │
                │ with explicit│
                │ confidence & │
                │ data fusion  │
                └──────────────┘
```

## Prompt Combination Logic

The engine combines prompts in this order:

```python
full_prompt = f"""
{self.system_prompt}

{self.policy_prompt}

{self.reasoning_prompt}

{self.context_prompt.format(context=context_json)}

USER QUESTION:
{question}

{self.output_prompt}
"""
```

## Data Fusion Workflow

```
┌─────────────────────────────────────────────────────────┐
│ STEP 1: VISION DATA ANALYSIS (system.txt + reasoning)  │
│ • What diseases detected?                               │
│ • What is detection confidence?                         │
│ • Are symptoms present or absent?                       │
│ • What is image quality?                                │
└─────────────────────────────────────────────────────────┘
                            │
┌──────────────────────────▼──────────────────────────────┐
│ STEP 2: SENSOR DATA ANALYSIS (system.txt + reasoning)  │
│ • What risk type is indicated?                          │
│ • What is the stress level (0-1)?                       │
│ • Do sensors show normal/abnormal conditions?           │
│ • What is the time-series trend?                        │
└──────────────────────────────────────────────────────────┘
                            │
┌──────────────────────────▼──────────────────────────────┐
│ STEP 3: DATA AGREEMENT ASSESSMENT (reasoning.txt)      │
│ • Do vision + sensors agree?                            │
│ • Are they indicating same problem?                     │
│ • Or different problems?                                │
│ • Or is data missing?                                   │
└──────────────────────────────────────────────────────────┘
                            │
┌──────────────────────────▼──────────────────────────────┐
│ STEP 4: CONFIDENCE CALIBRATION (system.txt)            │
│ Agreement on same issue    → HIGH confidence             │
│ One data source available  → MEDIUM confidence           │
│ Conflicting signals        → LOW confidence              │
│ No data                    → Cannot assess               │
└──────────────────────────────────────────────────────────┘
                            │
┌──────────────────────────▼──────────────────────────────┐
│ STEP 5: ACTION SCALING (policy.txt)                    │
│ High confidence    → Strong, specific recommendations    │
│ Medium confidence  → Moderate recommendations + observe  │
│ Low confidence     → Monitoring + gather more data       │
│ Cannot assess      → Request specific additional data    │
└──────────────────────────────────────────────────────────┘
                            │
┌──────────────────────────▼──────────────────────────────┐
│ STEP 6: FORMAT & DELIVER (output.txt)                  │
│ • Plant status (sentence)                               │
│ • Data summary (what vision/sensors found + agreement)   │
│ • Explanation (evidence-based, 2-3 sentences)           │
│ • Recommended actions (scaled by confidence)            │
│ • Confidence level + justification                      │
└──────────────────────────────────────────────────────────┘
```

## Confidence Calibration Rules

```
┌──────────────────────────────────────────────────────────────┐
│ AGREEMENT                                                    │
├─────────────────────────────────────────────────────────────┤
│ Vision & Sensors AGREE on same condition                    │
│ → CONFIDENCE = HIGH                                         │
│ → Recommendation: Strong, specific actions                  │
│ → Example: Fungal disease detected (vision) +               │
│   fungal risk measured (sensors) = Act with confidence      │
└──────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────┐
│ PARTIAL DATA                                                │
├─────────────────────────────────────────────────────────────┤
│ Either Vision OR Sensors available (not both)               │
│ → CONFIDENCE = MEDIUM                                       │
│ → Recommendation: Moderate actions + observation            │
│ → Example: Leaf discoloration observed (vision) but        │
│   no sensors = Monitor closely, gather sensor data         │
└──────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────┐
│ CONFLICT                                                    │
├─────────────────────────────────────────────────────────────┤
│ Vision & Sensors indicate DIFFERENT conditions             │
│ → CONFIDENCE = LOW                                          │
│ → Recommendation: Continue monitoring + gather clarity      │
│ → Example: Leaf spots detected (vision) but                │
│   normal sensors = Monitor for progression                 │
└──────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────┐
│ INSUFFICIENT DATA                                           │
├─────────────────────────────────────────────────────────────┤
│ Neither Vision NOR Sensors available                        │
│ → CONFIDENCE = CANNOT ASSESS                                │
│ → Recommendation: Request specific data type needed         │
│ → Example: No image, no sensors = "Provide image or        │
│   enable sensors to assess plant condition"                │
└──────────────────────────────────────────────────────────────┘
```

## Example: Fungal Risk Case

```
INPUT:
├─ Vision:    Fungal leaf spot (confidence 0.82)
├─ Sensors:   Risk type = "fungal", stress level = 0.7
├─ Agreement: true
└─ Question:  "What is happening to my plant?"

PROCESSING:
├─ Step 1: Vision analysis
│  └─ Disease: fungal_leaf_spot (0.82 confidence)
├─ Step 2: Sensor analysis
│  └─ Risk: fungal (stress 0.7 = significant)
├─ Step 3: Agreement
│  └─ YES - both indicate fungal problem
├─ Step 4: Confidence calibration
│  └─ HIGH (agreement on same issue)
└─ Step 5: Action scaling
   └─ Strong, specific recommendations

OUTPUT:
┌─────────────────────────────────────────────┐
│ **Plant status:**                           │
│ The plant shows signs of fungal stress.     │
│                                             │
│ **Data summary:**                           │
│ Vision: Fungal leaf spot detected (0.82).   │
│ Sensors: Fungal risk with stress 0.7.       │
│ Agreement: Yes - both sources align.        │
│                                             │
│ **Explanation:**                            │
│ Visual symptoms and environmental stress    │
│ both confirm fungal risk. Immediate action  │
│ recommended to prevent spread.              │
│                                             │
│ **Recommended actions:**                    │
│ - Reduce excess moisture around plant       │
│ - Improve air circulation                   │
│ - Monitor daily for progression             │
│ - Consider fungicide treatment if worsens   │
│                                             │
│ **Confidence level:**                       │
│ high                                        │
│ Reason: Vision and sensors both indicate   │
│ fungal risk with strong agreement.         │
└─────────────────────────────────────────────┘
```
