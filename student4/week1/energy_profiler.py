"""Optional smoke test for CodeCarbon, separate from the phone simulation."""
from pathlib import Path
import sys
from time import perf_counter

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from student4.cpu_tracker import checked_energy, cpu_tracker


def main():
    tracker = cpu_tracker("FedStream profiler check")
    tracker.start()
    try:
        start = perf_counter()
        repeats = 0
        while perf_counter() - start < 5:
            sum(i * i for i in range(100000))
            repeats += 1
        elapsed = perf_counter() - start
    finally:
        emissions = tracker.stop()
    data = checked_energy(tracker)
    print("Test loops:", repeats, "Elapsed seconds:", elapsed)
    print("CPU tracking:", tracker.cpu_method)
    print("Estimated CPU + RAM energy (J):", (data.cpu_energy + data.ram_energy) * 3600000)
    print("Estimated emissions (kg CO2e):", emissions)


if __name__ == "__main__":
    main()
