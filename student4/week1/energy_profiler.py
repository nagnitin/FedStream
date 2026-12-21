from codecarbon import EmissionsTracker
import timer
tracker = EmissionsTracker(
    project_name="FedStream",
    measure_power_secs=1
)
tracker.start()

start_time = time.perf_counter()
for i in range(10000000):
    x = i**2
end_time = time.perf_counter()

emissions = tracker.stop()

latency = end_time - start_time

print("Execution time:", latency, "seconds")
print("Carbon emissions:", emissions, "kg CO2eq")