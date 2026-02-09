from vision.inference.predictor import Predictor

predictor = Predictor(
    checkpoint_path="vision/models/checkpoints/sanity.pt",
    dataset_root="vision/data/raw/plant-disease-detection"
)

result = predictor.predict(
    "vision/data/raw/plant-disease-detection/Tomato_healthy/65d89a16-45b5-4ce7-9dad-f702c4b14e95___RS_HL 9896.JPG",
    threshold=0.5
)

print(result)
