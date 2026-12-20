"""flowscope: record, replay and inspect flow matching sampling trajectories."""

__version__ = "0.1.0"

from .recorder import Probe, StepInfo, branch, record, resume
from .schedules import get_schedule
from .solvers import SOLVERS, get_solver
from .trace import Trace, load_trace, load_traces, read_manifest, save_traces

__all__ = [
    "__version__",
    "Probe",
    "StepInfo",
    "SOLVERS",
    "Trace",
    "branch",
    "get_schedule",
    "get_solver",
    "load_trace",
    "load_traces",
    "read_manifest",
    "record",
    "resume",
    "save_traces",
]
