from vision.inference.predictor import Predictor
from sensors.simulators import SensorSimulator
from sensors.analysis import build_plant_state
from common.fusion import fuse_context
from common.schemas import VisionOutput

def main():

    # --- vision ---
    predictor = Predictor(
        checkpoint_path="vision/models/checkpoints/sanity.pt",
        dataset_root="vision/data/raw/plant-disease-detection"
    )

    raw_vision = predictor.predict(
        "vision/data/raw/plant-disease-detection/Tomato_healthy/65d89a16-45b5-4ce7-9dad-f702c4b14e95___RS_HL 9896.JPG",
        threshold=0.3
    )

    vision = VisionOutput(**raw_vision)

    # --- sensors ---
    sim = SensorSimulator("Tomato")
    sensors = build_plant_state(sim.read())

    # --- fusion ---
    context = fuse_context(vision, sensors)

    print("\n=== PLANT CONTEXT ===")
    print(context)
    print("\nEXPLANATION:")
    print(context.explanation)
    print("AGREEMENT:", getattr(context, "agreement", None))

if __name__ == "__main__":
    main()
