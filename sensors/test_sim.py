from sensors.simulators import SensorSimulator
from sensors.analysis import build_plant_state


def main():
    simulator = SensorSimulator(plant_type="Tomato")

    for i in range(5):
        reading = simulator.read()
        state = build_plant_state(reading)

        print(f"\n--- SAMPLE {i+1} ---")
        print("SENSOR READING:")
        print(reading)

        print("PLANT STATE:")
        print(state)


if __name__ == "__main__":
    main()
