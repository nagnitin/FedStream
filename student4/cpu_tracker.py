"""Offline, CPU + RAM only. Tested with the CodeCarbon 3.3.3 hardware API."""
from importlib.metadata import version

from codecarbon import OfflineEmissionsTracker
from codecarbon.core.resource_tracker import ResourceTracker


class LaptopTracker(OfflineEmissionsTracker):
    # gpu_ids=[] still initializes GPU telemetry in this release.
    # Keep CodeCarbon's own CPU and RAM backends, without changing global state.
    def _initialize_hardware_tracking(self):
        devices = ResourceTracker(self)
        devices.set_RAM_tracking()
        devices.set_CPU_tracking()
        self._conf.update(gpu_count=0, gpu_model="", gpu_ids=[],
                          hardware=[item.description() for item in self._hardware])
        self.cpu_method = devices.cpu_tracker


def cpu_tracker(project):
    if version("codecarbon") != "3.3.3":
        raise RuntimeError("Install codecarbon==3.3.3 for the CPU-only adapter")
    return LaptopTracker(project_name=project, country_iso_code="IND",
                         tracking_mode="process", measure_power_secs=1,
                         output_methods=[], log_level="warning")


def checked_energy(tracker):
    data = tracker.final_emissions_data
    if (data is None or data.gpu_energy != 0 or not data.cpu_energy > 0
            or not data.ram_energy >= 0):
        raise RuntimeError("Missing CPU/RAM data or unexpected GPU energy")
    return data
