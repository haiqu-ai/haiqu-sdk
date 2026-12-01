"""
The Haiqu SDK: Schemas and data models used for analytics, data loading and run workflows.
"""

from contextvars import ContextVar
import enum
import math
from datetime import datetime
from functools import cached_property
import time
import warnings
from typing import Annotated, Any, Callable, Dict, Iterable, Literal, Optional, Union, List, Tuple, cast
import json
import numpy as np
import sympy

from pydantic import BaseModel, ConfigDict, TypeAdapter, Field, ValidationInfo, field_validator, model_validator

# from qiskit.transpiler import Target

from . import gates
from . import errors
from . import exceptions
from .constants import (
    DASHBOARD_CIRCUIT_PATH,
    DASHBOARD_EXPERIMENT_PATH,
    DASHBOARD_JOB_PATH,
    DASHBOARD_URI,
    MAX_COMPRESSION_QUBITS,
    MAX_COMPRESSION_TIME,
    MAX_DATA_LOADING_TIME,
    MAX_DL_BOND_DIM_LAYER,
    MAX_DL_EME_DENSITY,
    MAX_DL_FINE_TUNING_ITERATIONS,
    MAX_DL_LAYERS,
    MAX_DL_QUBITS,
    MAX_DL_VECTOR_QUBITS,
    MAX_MATH_EXPRESSION_LENGTH,
    MAX_OBSERVABLE_QUBITS,
    MAX_ORBITALS,
    MAX_TOMOGRAPHY_AXIS_QUBITS,
    MAX_TOMOGRAPHY_GRID_POINTS,
    MIN_DL_INTERVAL_WIDTH,
)
from .errors import JUPYTER_LAB  # TODO: find better place for this constant
from ._function_basis import axis_basis, axis_basis_expressions, check_family, contract, contract_expressions
from .handles import Handle
from .hybrid import HybridProgram, layers as hybrid_layers
from .utils import from_qpy, setup_logger, tuple_to_sparse_op
from .qml.compression_options import CompressionOptions
from .qml.optimizer import NFTOptimizerOptions, OptimizerOptionsUnion

JOB_POLL_DELAY = 5
JOB_POLL_MAX_TIMES = 60

CORE_METRICS = (
    "qubits",
    "num_qubits_active",
    "num_parameters",
    "depth",
    "depth_2q",
    "gates_1q",
    "gates_2q",
    "other_ops",
    "other_gates",
    "gates_total",
    "instructions_total",
)
ADVANCED_METRICS = (
    "program_communication",
    "critical_depth",
    "entanglement_ratio",
    "parallelism",
    "liveness",
    "kl_divergence",
)
QML_METRICS = (
    "entanglement_capability",
    "expressibility",
    "quantum_fisher_information_matrix",
)

# The layers of a program that HybridJobModel.draw can show.
HYBRIDJOB_DRAWABLE_LAYERS = (
    hybrid_layers.InputLayer,
    hybrid_layers.PackingLayer,
    hybrid_layers.TranspilationLayer,
    hybrid_layers.EstimatorLayer,
    hybrid_layers.DistributionMitigationLayer,
    hybrid_layers.DeviceLayer,
)

logger = setup_logger(__name__)


_current_client = ContextVar("_current_client")


class ClientMixin:
    """Mixin for models that need access to an ``ApiClient``."""

    def model_post_init(self, *args, **kwargs) -> None:
        super().model_post_init(*args, **kwargs)
        self._client = _current_client.get(None)


def _dashboard_url(client, path: str) -> str:
    """Return the URL of ``path`` on the Haiqu Dashboard that belongs to the client's API service."""
    return (client.dashboard_uri if client is not None else DASHBOARD_URI) + path


class ParseIterableMixin:
    """Mixin for parsing JSON list with items."""

    @classmethod
    def parse_items(cls, items: Iterable) -> Iterable:
        """Parses JSON list with items"""
        ItemsList = TypeAdapter(Iterable[cls])
        return list(ItemsList.validate_python(items))


class ArtifactModel(BaseModel, ParseIterableMixin):
    """Artifact model."""

    name: str
    artifact_type: str
    artifact_data: Optional[Any] = None
    creation_date: Optional[datetime] = None
    last_updated: Optional[datetime] = None


class ExperimentSubmitModel(BaseModel):
    """Experiment submit payload data model."""

    name: Annotated[str, Field(max_length=200)]
    description: Optional[str] = ""
    tags: Optional[Annotated[str, Field(max_length=1024)]] = ""
    metrics: Optional[dict] = {}


class ExperimentUpdateModel(BaseModel):
    """Experiment update payload data model."""

    name: Optional[Annotated[str, Field(max_length=200)]] = None
    description: Optional[str] = None


class UserModel(BaseModel):
    """
    User model.

    MVP: Haiqu user is created by Haiqu team, auth with username/password.
    V2: Haiqu API user is OAuth authenticated user from IBM, Google, etc.
    """

    model_config = ConfigDict(from_attributes=True)

    email: str
    username: str
    first_name: str
    last_name: str
    api_access_key: str
    handle: Optional[str] = None

    def full_name(self):
        return f"{self.first_name} {self.last_name}"


class HandleSubmitModel(BaseModel):
    """
    A request to choose the handle that names you in the Haiqu cloud. A handle cannot be changed once set!
    """

    handle: Handle


class ExperimentOwnerModel(BaseModel):
    """Public details of the user who owns an experiment."""

    model_config = ConfigDict(from_attributes=True)

    first_name: str
    last_name: str

    def full_name(self):
        return f"{self.first_name} {self.last_name}"


class ReferenceModel(BaseModel, ParseIterableMixin):
    """Key metrics data model."""

    name: str
    program_communication: float
    critical_depth: float
    entanglement_ratio: float
    parallelism: float
    liveness: float


class BaseExperimentModel(BaseModel, ParseIterableMixin):
    """
    Base Experiment model.
    It is used as the base for the following classes:
    * ExperimentModel - general model used by the SDK
    * ContextExperimentModel - model with additional context used by the MCP (API)
    """

    id: str
    name: str
    description: str
    creation_date: datetime
    tags: Optional[str] = ""
    circuits_count: Optional[int] = 0
    jobs_count: Optional[int] = 0
    last_action_date: Optional[datetime] = None

    def __repr__(self):
        return f"Experiment {self.name!r}"


class ExperimentModel(ClientMixin, BaseExperimentModel):
    """
    Experiment model.

    Haiqu experiment is a parent/organizer entity for circuits and jobs.
    """

    user_id: int
    user: ExperimentOwnerModel
    metrics: Optional[dict] = {}

    @property
    def dashboard_url(self) -> str:
        """Link to the experiment on the Haiqu Dashboard."""
        return _dashboard_url(self._client, DASHBOARD_EXPERIMENT_PATH.format(experiment_id=self.id))


class CircuitSubmitModel(BaseModel):
    """Circuit submit payload data model."""

    experiment_id: str
    name: Annotated[str, Field(max_length=200)] = ""
    description: Optional[Annotated[str, Field(max_length=1024)]] = ""
    qpy_dump: str
    hash: str
    tags: Optional[Annotated[str, Field(max_length=1024)]] = ""
    metrics: Optional[dict] = {}


class SubmitMetricsModel(BaseModel):
    """Circuit metrics submit payload data model."""

    metrics: dict


class CircuitStatus(enum.Enum):
    """Class for circuit analytics calculation job status."""

    SUBMITTED = "Submitted"
    RUNNING = "Running analytics computation"
    CORE_METRICS = "Core metrics computation is done"
    ADVANCED_METRICS = "Advanced metrics computation is done"
    QML_METRICS = "Parameterized QML metrics computation is done"
    EVOLUTION = "Evolution computation is done"
    DONE = "Done"
    ERROR = "Error"


CIRCUIT_DONE_STATUSES = (
    CircuitStatus.DONE,
    CircuitStatus.ERROR,
)

CORE_METRICS_READY_STATUSES = (
    CircuitStatus.CORE_METRICS,
    CircuitStatus.ADVANCED_METRICS,
    CircuitStatus.QML_METRICS,
    CircuitStatus.EVOLUTION,
    CircuitStatus.DONE,
    CircuitStatus.ERROR,
)

ADVANCED_METRICS_READY_STATUSES = (
    CircuitStatus.ADVANCED_METRICS,
    CircuitStatus.QML_METRICS,
    CircuitStatus.EVOLUTION,
    CircuitStatus.DONE,
    CircuitStatus.ERROR,
)

QML_METRICS_READY_STATUSES = (
    CircuitStatus.QML_METRICS,
    CircuitStatus.EVOLUTION,
    CircuitStatus.DONE,
    CircuitStatus.ERROR,
)

EVOLUTION_READY_STATUSES = (
    CircuitStatus.EVOLUTION,
    CircuitStatus.DONE,
    CircuitStatus.ERROR,
)


class AnalyticsType(enum.Enum):
    """Class for circuit analytics type."""

    CORE_METRICS = "core"
    ADVANCED_METRICS = "advanced"
    QML_METRICS = "qml"
    EVOLUTION = "evolution"


class CircuitWidgets(enum.Enum):
    """Class for different Jupyter widgets/plots."""

    DETAILS = "Details"
    RADAR = "Radar Plot"
    DIVERSITY = "Gate Diversity"
    LIVENESS = "Liveness per Qubit"
    CORRELATION = "Correlation Matrix"

    EVOLUTION = "Evolution"
    KL_DIVERGENCE = "KL Divergence"
    REALITY_CHECK = "Reality Check"
    TRANSPILATION_PASSES = "Transpilation Passes"
    QUBITS_MAPPING = "Qubits Mapping"


class CircuitAnalyticsModel(BaseModel):
    """Data model for circuit metrics."""

    # Core metrics
    qubits: int = Field(ge=1, description="Number of qubits (must be >= 1)")
    num_qubits_active: Optional[int] = None
    num_parameters: Optional[int] = None
    depth: int
    depth_2q: int
    gates_1q: int
    gates_2q: int
    other_gates: Optional[int] = None
    gates_total: int
    other_ops: int
    instructions_total: Optional[int] = None
    operations_counts: Optional[dict] = None

    # Advanced metrics
    gate_size_distribution: Optional[dict[int, float]] = None
    gate_diversity: Optional[dict[str, float]] = None
    gate_diversity_basis_gates: Optional[dict[str, float]] = None
    gate_count_distribution: Optional[dict[str, int]] = None
    program_communication: Optional[Union[float, str]] = "N/A"
    critical_depth: Optional[Union[float, str]] = "N/A"
    entanglement_ratio: Optional[Union[float, str]] = "N/A"
    parallelism: Optional[Union[float, str]] = "N/A"
    liveness_per_qubit: Optional[Union[list, str]] = "N/A"
    liveness: Optional[Union[float, str]] = "N/A"
    correlation_matrix: Optional[dict] = None

    # KL divergence between given circuit output distribution and uniform distribution
    kl_divergence: Optional[Union[float, str]] = "N/A"

    # QML metrics (parameterized circuits only)
    entanglement_capability: Optional[Union[float, str]] = "N/A"
    expressibility: Optional[Union[float, str]] = "N/A"
    quantum_fisher_information_matrix: Optional[Union[list, str]] = "N/A"

    # Circuit representation in basis gates (e.g.: "RX", "RY", "RZ", "CX")
    circuit_normalized: Optional[str] = None


class CircuitProxyPerformanceModel(BaseModel):
    """Estimated execution performance for a transpiled circuit."""

    estimated_fidelity: Optional[float] = None
    estimated_survival_rate: Optional[float] = None


class CircuitEvolutionModel(BaseModel):
    """
    Data model for circuit evolution.
    """

    metrics: Union[list, str]
    # For large circuits could be not possible to compute:
    kl_divergence: Optional[Union[list, str]] = None
    reality_check: Optional[Union[list, str]] = None


class BaseCircuitModel(BaseModel, ParseIterableMixin):
    """
    Base Circuit model.
    It is used as the base for the following classes:
    * CircuitModel - general model used by the SDK
    * ContextCircuitModel - model with additional context used by the MCP (API)
    """

    id: str
    hash: str
    name: str
    description: Optional[str] = ""
    creation_date: datetime
    user_id: int
    experiment_id: str
    tags: Optional[str] = ""
    status: CircuitStatus
    generated: bool
    parameters: Optional[dict] = None

    # Analytics data
    analytics: Optional[CircuitAnalyticsModel] = None

    # Transpilation-related properties
    transpilation_target: Optional[str] = None
    transpilation_options: Optional[dict] = None
    transpiled_circuit_ids: Optional[list[str]] = None

    # State compression information
    compressed_circuit_ids: Optional[list[str]] = None

    # Run information
    job_ids: Optional[list[str]] = None

    def __repr__(self):
        return f"Haiqu Circuit {self.name!r}"

    @property
    def num_qubits(self) -> int | None:
        if self.analytics:
            return self.analytics.qubits

    @property
    def depth(self) -> int | None:
        if self.analytics:
            return self.analytics.depth


class QECCircuitInfoModel(BaseModel):
    """QEC compilation information carried by a QEC-compiled circuit.

    The compiled circuits returned by a QEC compilation job hold this model in their ``qec``
    field, which marks them as ready to be passed to ``haiqu.qec_run``.

    Attributes:
        code_slug (str): Slug of the QEC code the circuit was compiled to.
        compilation_options (dict): The compilation options exactly as given to the compilation
            job, ``{}`` when none were given.
    """

    code_slug: str
    compilation_options: Optional[dict] = {}
    # Filled in by the service; opaque to the client
    register_map: Optional[dict] = None


class CircuitModel(ClientMixin, BaseCircuitModel):
    """
    Haiqu Circuit model for Analytics Workflows.

    Haiqu circuit is a quantum circuit logged in the Haiqu cloud or generated by Haiqu tools
    and enriched with analytics data. It wraps Qiskit QuantumCircuit (``qpy`` property, in the form of QPY dump)
    and provides additional methods for analytics and visualization.

    Cloud-computed structure metrics live on ``analytics`` (for example ``analytics.depth``,
    ``analytics.depth_2q``, ``analytics.gates_2q``); use :meth:`core_metrics` or :meth:`wait_for_analytics`
    if they are not yet populated.
    """

    qpy: Optional[str] = None

    # The evolution of metrics over the circuit slices
    evolution: Optional[CircuitEvolutionModel] = None

    # User-defined metrics or artifacts
    metrics: Optional[dict] = None

    # QEC compilation metadata, set by the service on compiled circuits
    qec: Optional[QECCircuitInfoModel] = None

    def __getattribute__(self, name):
        """Check the circuit analytics availability in case it is not yet ready or an error status."""
        if name in ("analytics", "evolution") and self.status == CircuitStatus.ERROR:
            raise exceptions.CircuitAnalyticsComputationError("Metrics not available, error during the analytics computation.")
        return super().__getattribute__(name)

    def __repr__(self):
        if errors.JUPYTER_LAB:
            return f"{super().__repr__()}\nView on Dashboard: {self.dashboard_url}"
        return super().__repr__()

    @property
    def dashboard_url(self) -> str:
        """Link to the circuit on the Haiqu Dashboard."""
        return _dashboard_url(self._client, DASHBOARD_CIRCUIT_PATH.format(circuit_id=self.id))

    def to_gate(self) -> gates.HaiquCircuitGate:
        """
        Convert the circuit into a :class:`~haiqu.sdk.gates.HaiquCircuitGate`.

        Examples:
            Get a gate from a circuit ID:

            >>> gate = haiqu.get_circuit("circ-12345678-1234-5678-1234-567812345678").to_gate()

            Include the gate in a larger circuit:

            >>> circuit = qiskit.QuantumCircuit(gate.num_qubits + 1)
            >>> circuit.h(range(gate.num_qubits))
            >>> circuit.append(gate, range(gate.num_qubits))
            >>> circuit.cx(range(gate.num_qubits), gate.num_qubits)
            >>> circuit.draw()
                 ┌───┐┌────────────────────────────────────────────────────────────┐
            q_0: ┤ H ├┤0                                                           ├──■────────────
                 ├───┤│                                                            │  │
            q_1: ┤ H ├┤1 Haiqucircuit(circ-12345678-1234-5678-1234-567812345678,3) ├──┼────■───────
                 ├───┤│                                                            │  │    │
            q_2: ┤ H ├┤2                                                           ├──┼────┼────■──
                 └───┘└────────────────────────────────────────────────────────────┘┌─┴─┐┌─┴─┐┌─┴─┐
            q_3: ───────────────────────────────────────────────────────────────────┤ X ├┤ X ├┤ X ├
                                                                                    └───┘└───┘└───┘

            Run the circuit:

            >>> circuit.measure_all()
            >>> haiqu.run(circuit, backend_name="aer_simulator")
        """
        if self.num_qubits is None:
            raise ValueError("Cannot convert to gate: number of gates not available.")

        return gates.HaiquCircuitGate(
            circuit_id=self.id,
            num_qubits=self.num_qubits,
        )

    @errors.graceful_api_errors_message
    def update_from_backend(self):
        """
        Update the circuit's status, analytics, and evolution fields from the backend API.
        """
        response: CircuitModel = self._client.get_circuit(circuit_id=self.id)
        self.status = response.status
        self.analytics = response.analytics
        self.evolution = response.evolution
        self.transpiled_circuit_ids = response.transpiled_circuit_ids

    @errors.graceful_api_errors_message
    def retrieve_status(self) -> CircuitStatus:
        """
        Query backend for the analytics computation status.
        """
        self.update_from_backend()
        return self.status

    @errors.graceful_api_errors_message
    def compute_analytics(self) -> None:
        """
        Explicitly fire the job to compute core analytics on the backend.
        """
        self._client.compute_analytics(circuit_id=self.id)

    @errors.graceful_api_errors_message
    def compute_advanced_metrics(self) -> None:
        """
        Fire the job to compute advanced metrics on the backend. By default, the advanced metrics are not computed
        when the circuit is logged or generated, but it can be triggered with this method.
        """
        if self.status in ADVANCED_METRICS_READY_STATUSES:
            return

        self._client.compute_analytics(
            circuit_id=self.id,
            analytics_type=AnalyticsType.ADVANCED_METRICS,
        )

    @errors.graceful_api_errors_message
    def compute_qml_metrics(self) -> None:
        """
        Fire the job to compute QML metrics on the backend. By default, the QML metrics are not computed
        when the circuit is logged or generated, but it can be triggered with this method.
        """
        if self.status in QML_METRICS_READY_STATUSES:
            return

        self._client.compute_analytics(
            circuit_id=self.id,
            analytics_type=AnalyticsType.QML_METRICS,
        )

    @errors.graceful_api_errors_message
    def compute_evolution(self) -> None:
        """
        Fire the job to compute evolution on the backend. By default, the evolution metrics are not computed
        when the circuit is logged or generated, but it can be triggered with this method.
        """
        if self.status in EVOLUTION_READY_STATUSES:
            return

        self._client.compute_analytics(
            circuit_id=self.id,
            analytics_type=AnalyticsType.EVOLUTION,
        )

    def wait_for_analytics(
        self,
        target_status: list = CORE_METRICS_READY_STATUSES,
        widget: bool = True,
        widget_title: str = "ANALYTICS STATUS",
    ):
        """
        Poll the analytics job. Block and wait for the job to complete.
        Warn user in case it takes too long, and raise an exception in script mode.

        Args:
            target_status (list[CircuitStatus]): The status(es) to wait for.
            widget (bool): If ``True`` (default), render the Jupyter widget and return ``None``.
            widget_title (str): The title to display in the widget.
        """
        from haiqu.sdk.wiz.jupyter import job_progress_widget

        def _log_or_widget(widget_logs: str, logger_logs: str):
            if widget:
                job_progress_widget(widget_title, widget_logs)
            else:
                logger.info(logger_logs)

        if self.status in target_status:
            return

        logs = """Polling the API for the status of the analytics computation...\n"""
        _log_or_widget(logs, logs.strip())  # for the first log entry in case of script mode

        attempts = 1

        try:
            while True:
                status = self.retrieve_status()
                if status in target_status:
                    logs += f"\nDONE: {status.value}"
                    _log_or_widget(logs, f"DONE: {status.value}")
                    break
                logs += f"#{attempts} Status: {status.value}\n"
                _log_or_widget(logs, f"#{attempts} Status: {status.value}")

                attempts += 1
                if attempts == JOB_POLL_MAX_TIMES:
                    logs += """\nMaximum number of attempts reached.

For the large circuits, computing metrics (especially the evolution of
the metrics over the circuit) could take some time."""
                    _log_or_widget(logs, "Maximum number of attempts reached.")
                    if not widget:
                        raise exceptions.CircuitAnalyticsComputationError(
                            "Maximum number of attempts reached while waiting for analytics computation."
                        )
                    break
                time.sleep(JOB_POLL_DELAY)
        except KeyboardInterrupt:
            return

    def wait_for_advanced_metrics(
        self,
        widget: bool = True,
        widget_title: str = "ADVANCED ANALYTICS STATUS",
    ):
        """
        Poll the advanced analytics job. Block and wait for the job to complete.

        Args:
            widget (bool): If ``True`` (default), render the list as a Jupyter widget and return ``None``.
            widget_title (str): The title to display in the widget.
        """
        self.wait_for_analytics(
            target_status=ADVANCED_METRICS_READY_STATUSES,
            widget=widget,
            widget_title=widget_title,
        )

    def wait_for_qml_metrics(
        self,
        widget: bool = True,
        widget_title: str = "QML ANALYTICS STATUS",
    ):
        """
        Poll the QML analytics job. Block and wait for the job to complete.

        Args:
            widget (bool): If ``True`` (default), render the list as a Jupyter widget and return ``None``.
            widget_title (str): The title to display in the widget.
        """
        self.wait_for_analytics(
            target_status=QML_METRICS_READY_STATUSES,
            widget=widget,
            widget_title=widget_title,
        )

    @errors.graceful_api_errors_message
    def all_metrics(
        self,
        help: bool = False,
        tiles_layout: bool = False,
        widget: bool = None,
    ):
        """
        Render the widget displaying the table of all analytics metrics or return the dict with all metrics.

        The basic and advanced analysis reveals insights into critical components of the circuit,
        connectivity, the depth of two-qubit interactions, the degree of entanglement present,
        and the circuit's capacity to execute operations concurrently.

        The default behavior is to auto-detect the environment and render the widget in Jupyter and return the dict
        in scripts, but it can be overridden with ``widget=True/False`` switch.

        Args:
            help (bool): Wherever possible, display a column providing assistance for each metric.
            tiles_layout (bool): The tiles layout render widget with "float" CSS style.
            widget (bool): The switch to force rendering the widget in Jupyter or return a dict.

        Returns:
            dict | None: The dict with all metrics or ``None`` if ``widget=True`` or Jupyter environment.
        """
        from haiqu.sdk.wiz.jupyter import generate_widget_id, loggable_widget, metrics_as_table

        widget = JUPYTER_LAB if widget is None else widget

        self.compute_advanced_metrics()
        self.wait_for_advanced_metrics(widget=widget)
        if not widget:
            return self.analytics.model_dump()

        widget_id = generate_widget_id()

        return loggable_widget(
            self,
            artifact_type="All Metrics",
            html_str=metrics_as_table(
                self,
                help=help,
                tiles_layout=tiles_layout,
                widget_id=widget_id,
            ),
            widget_id=widget_id,
        )

    @errors.graceful_api_errors_message
    def core_metrics(
        self,
        help: bool = False,
        tiles_layout: bool = False,
        widget: bool = None,
    ):
        """
        Render the widget displaying the table of core analytics metrics or return the dict withcore metrics.

        The core analysis provides insights into the high-level structure of the quantum circuit.

        The default behavior is to auto-detect the environment and render the widget in Jupyter and return the dict
        in scripts, but it can be overridden with ``widget=True/False`` switch.

        Args:
            help (bool): Wherever possible, display a column providing assistance for each metric.
            tiles_layout (bool): The tiles layout render widget with "float" CSS style.
            widget (bool): The switch to force rendering the widget in Jupyter or return a dict.

        Returns:
            dict | None: The dict with core metrics or ``None`` if ``widget=True`` or Jupyter environment.
        """
        from haiqu.sdk.wiz.jupyter import generate_widget_id, loggable_widget, metrics_as_table

        widget = JUPYTER_LAB if widget is None else widget

        self.wait_for_analytics(widget=widget)
        if not widget:
            return self.analytics.model_dump(include=CORE_METRICS)

        widget_id = generate_widget_id()

        return loggable_widget(
            self,
            artifact_type="Core Metrics",
            html_str=metrics_as_table(
                self,
                help=help,
                tiles_layout=tiles_layout,
                core_only=True,
                widget_id=widget_id,
            ),
            widget_id=widget_id,
        )

    @errors.graceful_api_errors_message
    def advanced_metrics(
        self,
        help: bool = False,
        tiles_layout: bool = False,
        widget: bool = None,
    ):
        """
        Render the widget displaying the table with advanced quantum circuit metrics or return the dict
        with advanced metrics.

        The advanced analysis reveals insights into critical components of the circuit,
        connectivity, the depth of two-qubit interactions, the degree of entanglement present,
        and the circuit's capacity to execute operations concurrently.

        The default behavior is to auto-detect the environment and render the widget in Jupyter and return the dict
        in scripts, but it can be overridden with ``widget=True/False`` switch.

        Args:
            help (bool): Wherever possible, display a column providing assistance for each metric.
            tiles_layout (bool): The tiles layout render widget with "float" CSS style.
            widget (bool): The switch to force rendering the widget in Jupyter or return a dict.

        Returns:
            dict | None: The dict with advanced metrics or ``None`` if ``widget=True`` or Jupyter environment.
        """
        from haiqu.sdk.wiz.jupyter import generate_widget_id, loggable_widget, metrics_as_table

        widget = JUPYTER_LAB if widget is None else widget

        self.compute_advanced_metrics()
        self.wait_for_advanced_metrics(widget=widget)
        if not widget:
            return self.analytics.model_dump(include=ADVANCED_METRICS)

        widget_id = generate_widget_id()

        return loggable_widget(
            self,
            artifact_type="Advanced Metrics",
            html_str=metrics_as_table(
                self,
                help=help,
                tiles_layout=tiles_layout,
                advanced_only=True,
                widget_id=widget_id,
            ),
            widget_id=widget_id,
        )

    @errors.graceful_api_errors_message
    def qml_metrics(
        self,
        help: bool = False,
        tiles_layout: bool = False,
        widget: bool = None,
    ):
        """
        Render the widget displaying the table with QML metrics for parameterized quantum
        circuits or return the dict with QML metrics.

        The QML analysis reveals insights into a parameterized circuit's ability to generate entangled states,
        output state diversity, and sensitivity to parameters.

        The default behavior is to auto-detect the environment and render the widget in Jupyter and return the dict
        in scripts, but it can be overridden with ``widget=True/False`` switch.

        NOTE: The quantum Fisher information matrix is not displayed in the widget, but is returned in the dict.

        Args:
            help (bool): Wherever possible, display a column providing assistance for each metric.
            tiles_layout (bool): The tiles layout render widget with "float" CSS style.
            widget (bool): The switch to force rendering the widget in Jupyter or return a dict.

        Returns:
            dict | None: The dict with QML metrics or ``None`` if ``widget=True`` or Jupyter environment.
        """
        from haiqu.sdk.wiz.jupyter import generate_widget_id, loggable_widget, metrics_as_table

        widget = JUPYTER_LAB if widget is None else widget

        self.compute_qml_metrics()
        self.wait_for_qml_metrics(widget=widget)
        if not widget:
            return self.analytics.model_dump(include=QML_METRICS)

        widget_id = generate_widget_id()

        return loggable_widget(
            self,
            artifact_type="QML Metrics",
            html_str=metrics_as_table(
                self,
                help=help,
                tiles_layout=tiles_layout,
                qml_only=True,
                widget_id=widget_id,
            ),
            widget_id=widget_id,
        )

    @staticmethod
    def compare_metrics(
        circuits: List["CircuitModel"],
        help: bool = False,
        tiles_layout: bool = False,
    ):
        """
        Render the widget displaying the table comparing core metrics of two circuits.

        Args:
            circuits (list[CircuitModel]): The circuits to compare.
            help (bool): Wherever possible, display a column providing assistance for each metric.
            tiles_layout (bool): The tiles layout render widget with "float" CSS style.

        Returns:
            str: Jupyter Lab Widget.
        """
        if not all(isinstance(circuit, CircuitModel) for circuit in circuits):
            raise ValueError(
                "The circuits must be CircuitModel instances. "
                "You can compare unlogged circuits by using haiqu.compare_metrics(*circuits)."
            )

        from haiqu.sdk.wiz.jupyter import generate_widget_id, loggable_widget, compare_metrics_as_table

        if not circuits:
            raise ValueError("At least one circuit is required.")

        widget_id = generate_widget_id()

        return loggable_widget(
            circuits[0],
            artifact_type="Circuit Comparison",
            html_str=compare_metrics_as_table(
                circuits,
                help=help,
                tiles_layout=tiles_layout,
                widget_id=widget_id,
            ),
            widget_id=widget_id,
            multiple_circuits=True,
        )

    @errors.graceful_api_errors_message
    def draw_radar(
        self,
        help: bool = False,
        tiles_layout: bool = False,
    ):
        """
        Render widget - the radar (wind-rose) plot.

        Args:
            help (bool): Wherever possible, display a column providing assistance for each metric.
            tiles_layout (bool): The tiles layout render widget with "float" CSS style.

        Returns:
            str: Jupyter Lab Widget.
        """
        from IPython.display import display, HTML
        from haiqu.sdk.wiz.jupyter import plot_radar

        self.compute_advanced_metrics()
        self.wait_for_advanced_metrics()
        return display(HTML(plot_radar(self, help=help, tiles_layout=tiles_layout)))

    @errors.graceful_api_errors_message
    def draw_gate_diversity(
        self,
        help: bool = False,
        tiles_layout: bool = False,
        basis_gates: bool = False,
    ):
        """
        Render widget - displays the quantity of different gates in the circuit.

        It has two modes: original and normalized to basis gates.

        Args:
            help (bool): Wherever possible, display a column providing assistance for each metric.
            tiles_layout (bool): The tiles layout render widget with "float" CSS style.
            basis_gates (bool): Render the normalized gates data.

        Returns:
            str: Jupyter Lab Widget.
        """
        from IPython.display import display, HTML
        from haiqu.sdk.wiz.jupyter import plot_gate_diversity

        self.compute_advanced_metrics()
        self.wait_for_advanced_metrics()
        return display(
            HTML(
                plot_gate_diversity(
                    self,
                    help=help,
                    tiles_layout=tiles_layout,
                    basis_gates=basis_gates,
                )
            )
        )

    @errors.graceful_api_errors_message
    def draw_liveness_per_qubit(
        self,
        help: bool = False,
        tiles_layout: bool = False,
    ):
        """
        Render the widget that displays the liveness per qubit plot.

        The liveness metrics indicate the frequency of qubit activity during
        execution relative to the total circuit depth, thereby reflecting qubit utilization.

        Args:
            help (bool): Wherever possible, display a column providing assistance for each metric.
            tiles_layout (bool): The tiles layout render widget with "float" CSS style.

        Returns:
            str: Jupyter Lab Widget.
        """
        from IPython.display import display, HTML
        from haiqu.sdk.wiz.jupyter import plot_liveness_per_qubit

        self.compute_advanced_metrics()
        self.wait_for_advanced_metrics()
        return display(HTML(plot_liveness_per_qubit(self, help=help, tiles_layout=tiles_layout)))

    @errors.graceful_api_errors_message
    def draw_correlation_matrix(
        self,
        help: bool = False,
        tiles_layout: bool = False,
    ):
        """
        Render a heatmap of qubits correlation, displaying interactions between qubits
        to visualize entanglement and connectivity.

        This helps optimize qubit placement on hardware.

        Args:
            help (bool): Wherever possible, display a column providing assistance for each metric.
            tiles_layout (bool): The tiles layout render widget with "float" CSS style.

        Returns:
            str: Jupyter Lab Widget.
        """
        from IPython.display import display, HTML
        from haiqu.sdk.wiz.jupyter import plot_correlation_matrix

        self.compute_advanced_metrics()
        self.wait_for_advanced_metrics()
        return display(HTML(plot_correlation_matrix(self, help=help, tiles_layout=tiles_layout)))

    @errors.graceful_api_errors_message
    def draw(self, style: str = "", return_artifact: bool = False):
        """Render a quantum circuit the cool way — neon, Japan 80s style.

        Args:
            style (str): The CSS class to use. The options are:

                         * "" (default): classic neutral style
                         * "haiqu_blue": Haiqu blue
                         * "haiqu_light": Haiqu light
                         * "haiqu_light2": Haiqu light (alternative)
                         * "haiqu_neutral": Haiqu neutral
                         * "haiqu_orange": Haiqu orange
                         * "haiqu_pink": Haiqu pink
                         * "neon": classic yellow neon
                         * "neutral": Haiqu light grey

            return_artifact (bool): Return the figure instead of rendering the circuit.

        Returns:
            matplotlib.figure.Figure | None: The circuit figure if `return_artifact`
                is True, otherwise None.
        """
        from haiqu.sdk.wiz.jupyter import draw_neon_circuit

        if self.qpy is not None:
            circuit = from_qpy(self.qpy)
        else:
            raise ValueError("This circuit cannot be drawn, as it has no QPY.")

        if return_artifact:
            return circuit.draw(output="mpl", fold=-1, style="bw")
        draw_neon_circuit(circuit=circuit, style=style)

    @errors.graceful_api_errors_message
    def draw_evolution(
        self,
        metric: str = "depth",
        help: bool = False,
        tiles_layout: bool = False,
    ):
        """
        Generate a plot showing the evolution of key circuit metrics.

        The original circuit is divided gate-by-gate or by some step,
        depending on the initial depth. Metrics are then calculated for each slice.
        This approach provides insights into how critical components of the circuit
        change over time, including connectivity, the depth of two-qubit interactions,
        the degree of entanglement, and the circuit's ability
        to perform operations concurrently.

        Args:
            metric (str): metric according to which to plot the evolution. Possible values are `depth`,
                          `gates_1q`, `gates_2q`, `gates_total`. Defaults to `depth`.
            help (bool): Wherever possible, display a column providing assistance for each metric.
            tiles_layout (bool): The tiles layout render widget with "float" CSS style.

        Returns:
            str: Jupyter Lab Widget.
        """
        from haiqu.sdk.wiz.jupyter import plot_circuit_evolution

        self.compute_evolution()
        self.wait_for_analytics(target_status=EVOLUTION_READY_STATUSES)
        return plot_circuit_evolution(
            circuit=self,
            metric=metric,
            help=help,
            tiles_layout=tiles_layout,
        )

    # -- JUPYTER WIDGETS ------------------------------------------------------
    @cached_property
    def benchmarks(self) -> Iterable:
        """Display circuit key metrics alongside with our pre-run benchmarks.
        API REST `help_benchmarks` queried for the benchmarks.

        Returns:
            Iterable: The benchmarks list with current circuit.
        """

        items = self._client.help_benchmarks()
        items.insert(
            0,
            ReferenceModel(
                name=self.name or self.id,
                program_communication=self.analytics.program_communication,
                critical_depth=self.analytics.critical_depth,
                entanglement_ratio=self.analytics.entanglement_ratio,
                parallelism=self.analytics.parallelism,
                liveness=self.analytics.liveness,
            ),
        )
        return items

    def transpilation_passes(self, device_id):
        """Jupyter widget: table with transpilation passes. Lazy import."""
        from haiqu.sdk.wiz.jupyter import transpilation_passes_as_table

        return transpilation_passes_as_table(self, device_id)


class JobType(enum.Enum):
    """Class for job types."""

    LOCAL = "User local job"
    ANALYTICS = "Analytics"  # circuit.analytics & circuit.evolution
    DEVICE_ANALYTICS = "Device specific analytics"  # circuit.transpilation
    DATA_LOADING = "Data Loading"
    HYBRID = "Hybrid"
    RUN = "Run"
    COMPRESSION = "State Compression"
    TRANSPILATION = "Transpilation"
    VARIATIONAL = "Variational"
    PRETRAINING = "Pretraining"
    SKQD = "SKQD"
    TOMOGRAPHY = "Tomography"
    QEC_COMPILATION = "QEC Compilation"
    QEC_RUN = "QEC Run"


class DataLoadingType(enum.Enum):
    """Class for `dl_type`."""

    DISTRIBUTION_LOADING = "DistributionLoading"
    MULTIVARIATE_DISTRIBUTION_LOADING = "MultivariateDistributionLoading"
    VECTOR_LOADING = "VectorLoading"
    BLOCK_VECTOR_LOADING = "BlockVectorLoading"
    ENTANGLED_MANIFOLD_EMBEDDING = "EntangledManifoldEmbedding"
    MPS_LOADING = "MpsLoading"
    FUNCTION_LOADING = "FunctionLoading"
    FOURIER_LOADING = "FourierLoading"


class RunJobType(enum.Enum):
    """Class for `run_type`."""

    DEVICE_RUN = "Run"  # TODO: consider splitting into QPU run and fake device/simulator run
    STATEVECTOR_RUN = "StatevectorRun"


class CompressionJobType(str, enum.Enum):
    """Class for `compression_type`."""

    STATE_COMPRESSION = "StateCompression"
    STATE_COMPRESSION_2D = "StateCompression2D"
    SU2_EQUIVARIANT_COMPILATION = "Su2EquivariantCompilation"


class JobStatus(enum.Enum):
    """Class for job status."""

    SUBMITTED = "Submitted"
    INITIALIZING = "Initializing"
    QUEUED = "Queued"
    VALIDATING = "Validating"
    RUNNING = "Running"
    CANCELLED = "Cancelled"
    DONE = "Done"
    ERROR = "Error"


UNFINISHED_JOB_STATUSES = set(
    [
        JobStatus.SUBMITTED,
        JobStatus.INITIALIZING,
        JobStatus.QUEUED,
        JobStatus.VALIDATING,
        JobStatus.RUNNING,
    ]
)

FINISHED_JOB_STATUSES = set(
    [
        JobStatus.DONE,
        JobStatus.ERROR,
        JobStatus.CANCELLED,
    ]
)

assert not (UNFINISHED_JOB_STATUSES & FINISHED_JOB_STATUSES), "Invalid job statuses"
assert set(JobStatus) == UNFINISHED_JOB_STATUSES | FINISHED_JOB_STATUSES, "Invalid job statuses"


class JobStatusModel(BaseModel):
    status: JobStatus


class BaseJobModel(ClientMixin, ParseIterableMixin, BaseModel):
    """
    Base schema for all jobs: data loading, execution, analytics,
    logged local jobs, etc.
    """

    model_config = ConfigDict(from_attributes=True)

    id: str
    name: Optional[str] = None
    description: Optional[str] = None
    user_id: int
    experiment_id: str
    status: JobStatus
    job_type: JobType
    device_id: Optional[str] = "Haiqu OS"
    creation_date: datetime
    run_date: Optional[datetime] = None
    finish_date: Optional[datetime] = None
    logs: Optional[str] = None
    quality: Optional[float] = None
    info: Optional[dict] = None
    time: Optional[float] = None
    parameters: Optional[dict | list] = None

    def __repr__(self):
        if errors.JUPYTER_LAB:
            return f"""{self.__class__.__name__} {repr(self.name or self.id)}
Run haiqu.list_jobs() to check its progress and access it by ID as haiqu.get_job("{self.id}").
Check further progress via: job.progress(), job.result()
View on Dashboard: {self.dashboard_url}"""
        else:
            return f"{self.__class__.__name__} {repr(self.name or self.id)}"

    @property
    def dashboard_url(self) -> str:
        """Link to the job on the Haiqu Dashboard."""
        return _dashboard_url(self._client, DASHBOARD_JOB_PATH.format(job_id=self.id))

    def _progress(self, widget_title: str):
        """
        Display the progress widget, stream logs from the job.
        """
        from haiqu.sdk.wiz.jupyter import job_progress_widget

        if self.status not in FINISHED_JOB_STATUSES:
            try:
                while True:
                    job_progress_widget(widget_title, self.logs)
                    if self.retrieve_status() in FINISHED_JOB_STATUSES:
                        break
                    time.sleep(JOB_POLL_DELAY)
            except KeyboardInterrupt:
                return

        job_progress_widget(widget_title, self.logs)

    def _retrieve_status(self) -> "BaseJobModel":
        """
        Query backend for the job status and update fields shared by all job models.
        """
        response: BaseJobModel = self._client.get_job(job_id=self.id)
        self.status = response.status
        self.logs = response.logs
        self.info = response.info
        self.time = response.time
        self.quality = response.quality
        return response

    def cancel(self) -> bool:
        """
        Cancel the job. Returns True if the job was successfully cancelled.
        """
        updated_job = self._client.cancel_job(job_id=self.id)
        self.status = updated_job.status
        self.logs = updated_job.logs
        return self.status == JobStatus.CANCELLED

    def restart(self) -> bool:
        """
        Restart the job. Returns True if the job was successfully restarted.
        """
        updated_job = self._client.restart_job(job_id=self.id)
        self.status = updated_job.status
        self.logs = updated_job.logs
        return self.status == JobStatus.SUBMITTED

    def draw(self, **kwargs):
        """Drawing is only supported for jobs that run circuits, such as those from ``haiqu.run()``."""
        raise NotImplementedError("Drawing is only supported for jobs that run circuits, such as those from haiqu.run().")

    def _failed_error(self) -> Exception:
        """The exception ``result`` raises for a failed job."""
        return Exception(f"Job has failed. Job runtime errors are present in logs:\n{self.logs}")

    def _cancelled_error(self) -> Exception:
        """The exception ``result`` raises for a cancelled job."""
        return Exception("Job was cancelled, result is not available")

    def result(self):
        """Baseline method for fetching results for a job.
        Waits till job is finished.
        Raises an exception if result is not available otherwise returns None.

        Returns:
            None
        """
        if self.status not in FINISHED_JOB_STATUSES:
            try:
                while True:
                    if self.retrieve_status() in FINISHED_JOB_STATUSES:
                        break
                    time.sleep(JOB_POLL_DELAY)
            except KeyboardInterrupt:
                return

        if self.status == JobStatus.ERROR:
            raise self._failed_error()
        elif self.status == JobStatus.CANCELLED:
            raise self._cancelled_error()
        elif self.status == JobStatus.DONE:
            return  # job was successfully finished
        else:
            raise NotImplementedError(f"Unexpected job status, when retrieving results: {self.status}")


class AnalyticsJobModel(BaseJobModel):
    """
    Analytics job
    """

    circuit_id: str
    analytics_type: AnalyticsType


class LocalJobModel(BaseJobModel):
    """
    Local user-run Job (regular Qiskit job).
    Flow:
        * user run normal Qiskit job
        * they use `haiqu.log(<job|result>)` to send it to Haiqu cloud for analysis.

    Qiskit and IBM runtime has several types of jobs and types of results.
    We do our best to analyze them all.
    """

    hash: str  # hash of the job/result used to prevent double-analyzing same job/result
    circuit_id: Optional[str] = ""
    backend_name: str
    results: Optional[str] = ""
    shot_local: Optional[str] = ""

    # User-defined metrics logged along with job
    metrics: Optional[dict] = {}


class DataLoadingSynthesisOptions(BaseModel):
    """Circuit synthesis parameters shared by every compilation method.

    Do not instantiate directly; use :class:`AnalyticalSynthesisOptions`,
    :class:`BlockwiseSynthesisOptions` or :class:`VariationalSynthesisOptions`.

    Each method accepts a different set of parameters, so passing one method's parameter to
    another is rejected rather than silently ignored.

    Args:
        fine_tuning_iterations: Maximum refinement iterations that are run after the circuit is
            built to improve the produced state. ``0`` skips the refinement. Defaults to 0.
    """

    model_config = ConfigDict(extra="forbid")

    fine_tuning_iterations: int = Field(default=0, ge=0, le=MAX_DL_FINE_TUNING_ITERATIONS)

    def __init__(self, **data):
        if type(self) is DataLoadingSynthesisOptions:
            raise TypeError(
                "DataLoadingSynthesisOptions cannot be instantiated directly. Use a subclass such as "
                "AnalyticalSynthesisOptions, BlockwiseSynthesisOptions or VariationalSynthesisOptions."
            )
        super().__init__(**data)


class AnalyticalSynthesisOptions(DataLoadingSynthesisOptions):
    """Synthesis options for the analytical compilation method.

    Builds a full disentangling layer at once in closed form, with gates as wide as the bond
    dimension requires. The cheapest of the three methods and the best fit for smooth,
    weakly entangled targets.

    Args:
        num_layers: Number of disentangling layers. More layers raise the fidelity at the cost
            of a deeper circuit. Defaults to 2.
        layer_type: Geometry of the disentangler staircase, one of ``"V"``, ``"linear"`` and
            ``"reverse_linear"``. Defaults to ``"V"``.
        bond_dim_layer: Bond dimension each layer is truncated to, which sets the width of that
            layer's gates. ``None`` sets it to the embedding's feature ``density``, and to 2 for a
            ``density`` below that, so that a layer is always wide enough to absorb one feature.
            It applies to the ``density`` in use, whether it was requested directly or derived from
            ``num_qubits``, and only :meth:`~haiqu.sdk.Haiqu.entangled_manifold_embedding` accepts
            it. Defaults to 2.
        entanglement_cutoff: Bonds carrying less entanglement than this threshold are left
            without a gate. Applied from the second layer onward. Defaults to ``1e-6``.

    Example:
        >>> from haiqu.sdk import AnalyticalSynthesisOptions
        >>> AnalyticalSynthesisOptions(num_layers=3, entanglement_cutoff=1e-8)
        >>> # the equivalent dict, which every data loading method also accepts
        >>> {"method": "analytical", "num_layers": 3, "entanglement_cutoff": 1e-8}
    """

    method: Literal["analytical"] = "analytical"
    num_layers: int = Field(default=2, ge=1, le=MAX_DL_LAYERS)
    layer_type: Literal["linear", "reverse_linear", "V"] = "V"
    bond_dim_layer: Optional[int] = Field(default=2, ge=1, le=MAX_DL_BOND_DIM_LAYER)
    entanglement_cutoff: float = Field(default=1e-6, ge=0, le=1)


class BlockwiseSynthesisOptions(DataLoadingSynthesisOptions):
    """Synthesis options for the blockwise compilation method.

    Builds each layer block by block.
    Uses optimal analytical synthesis for 2-qubit gates, optimal numerical
    synthesis for 3-qubit gates and variational synthesis for larger gates.
    Costs more classical time than the analytical method but tends to spend
    fewer CX gates for the same fidelity.

    Args:
        num_layers: Number of disentangling layers. More layers raise the fidelity at the cost
            of a deeper circuit. Defaults to 2.
        layer_type: Geometry of the disentangler staircase, one of ``"V"``, ``"linear"`` and
            ``"reverse_linear"``. Defaults to ``"V"``.
        bond_dim_layer: Bond dimension each layer is truncated to, which sets the width of that
            layer's gates. ``None`` sets it to the embedding's feature ``density``, and to 2 for a
            ``density`` below that, so that a layer is always wide enough to absorb one feature.
            It applies to the ``density`` in use, whether it was requested directly or derived from
            ``num_qubits``, and only :meth:`~haiqu.sdk.Haiqu.entangled_manifold_embedding` accepts
            it. Defaults to 2.

    Example:
        >>> from haiqu.sdk import BlockwiseSynthesisOptions
        >>> BlockwiseSynthesisOptions(num_layers=2, bond_dim_layer=4)
        >>> # the equivalent dict, which every data loading method also accepts
        >>> {"method": "blockwise", "num_layers": 2, "bond_dim_layer": 4}
    """

    method: Literal["blockwise"] = "blockwise"
    num_layers: int = Field(default=2, ge=1, le=MAX_DL_LAYERS)
    layer_type: Literal["linear", "reverse_linear", "V"] = "V"
    bond_dim_layer: Optional[int] = Field(default=2, ge=1, le=MAX_DL_BOND_DIM_LAYER)


class VariationalSynthesisOptions(DataLoadingSynthesisOptions):
    """Synthesis options for the variational compilation method.

    Performs variational synthesis of the quantum circuit which approximately matches
    the desired quantum state. Supports usage of a brickwork layer, which produces
    the shallowest circuits.

    Args:
        num_layers: Number of disentangling layers. More layers raise the fidelity at the cost
            of a deeper circuit. Defaults to 2.
        layer_type: Geometry of the gate layers, one of ``"brickwork"``, ``"V"``, ``"linear"`` and
            ``"reverse_linear"``. Defaults to ``"brickwork"``.
        gate_cnots: Number of CX gates in each two-qubit gate. More CX gates make a gate able
            to represent more entanglement. One of 1, 2 or 3. Defaults to 2.
        force_complex: Use complex rotations even when the target state is real. A real target
            is preparable with real rotations alone, which halves the parameter count if not forced.
            Defaults to ``False``.
        entanglement_cutoff: Bonds carrying less entanglement than this threshold are left
            without a gate. Defaults to ``1e-6``.

    Example:
        >>> from haiqu.sdk import VariationalSynthesisOptions
        >>> VariationalSynthesisOptions(num_layers=4, gate_cnots=3)
        >>> # the equivalent dict, which every data loading method also accepts
        >>> {"method": "variational", "num_layers": 4, "gate_cnots": 3}
    """

    method: Literal["variational"] = "variational"
    num_layers: int = Field(default=2, ge=1, le=MAX_DL_LAYERS)
    layer_type: Literal["linear", "reverse_linear", "V", "brickwork"] = "brickwork"
    gate_cnots: Literal[1, 2, 3] = 2
    force_complex: bool = False
    entanglement_cutoff: float = Field(default=1e-6, ge=0, le=1)


DataLoadingSynthesisOptionsUnion = Annotated[
    Union[AnalyticalSynthesisOptions, BlockwiseSynthesisOptions, VariationalSynthesisOptions],
    Field(discriminator="method"),
]

_SYNTHESIS_ADAPTER = TypeAdapter(DataLoadingSynthesisOptionsUnion)

# The parameters the loaders accepted before synthesis options replaced them.
_LEGACY_SYNTHESIS_PARAMS = ("num_layers", "truncation_cutoff", "fine_tuning_iterations")

# Legacy name -> current name. `truncation_cutoff` was renamed rather than replaced.
_LEGACY_SYNTHESIS_PARAM_MAP = {
    "num_layers": "num_layers",
    "truncation_cutoff": "entanglement_cutoff",
    "fine_tuning_iterations": "fine_tuning_iterations",
}


def validate_synthesis_options(synthesis_options) -> DataLoadingSynthesisOptions:
    """Validate user-supplied synthesis options into the model for their method.

    Args:
        synthesis_options: A ``dict`` or an already-constructed options object. A dict with no
            ``"method"`` key is read as analytical, which is the method the loaders used before
            the other two became selectable.

    Returns:
        DataLoadingSynthesisOptions: The subclass matching the requested method.

    Raises:
        pydantic.ValidationError: If the method is unknown, a value is out of range, or a key
            does not belong to the requested method.
    """
    if isinstance(synthesis_options, dict) and "method" not in synthesis_options:
        synthesis_options = {**synthesis_options, "method": "analytical"}
    return _SYNTHESIS_ADAPTER.validate_python(synthesis_options)


def resolve_synthesis_options(
    synthesis_options,
    dl_type: DataLoadingType,
    *,
    num_layers=None,
    truncation_cutoff=None,
    fine_tuning_iterations=None,
) -> dict:
    """Resolve a loader's synthesis options into the dict that goes into the job payload.

    The returned dict is complete: every parameter of the chosen method is present, so the
    backend runs the synthesis without filling anything in.

    Args:
        synthesis_options: A ``dict``, an options object, or ``None`` for the loader's default.
        dl_type: Which loader is being called, used to pick that loader's defaults.
        num_layers: Deprecated. Use ``synthesis_options``.
        truncation_cutoff: Deprecated. Renamed to ``entanglement_cutoff`` in the options.
        fine_tuning_iterations: Deprecated. Use ``synthesis_options``.

    Returns:
        dict: The resolved options.

    Raises:
        ValueError: If a deprecated parameter is combined with ``synthesis_options``, or if
            ``bond_dim_layer`` is ``None`` for a loader that has no feature density to take it from.
        pydantic.ValidationError: If the resulting options are not valid for their method.
    """
    legacy = {
        name: value
        for name, value in zip(_LEGACY_SYNTHESIS_PARAMS, (num_layers, truncation_cutoff, fine_tuning_iterations))
        if value is not None
    }

    if legacy and synthesis_options is not None:
        raise ValueError(
            f"synthesis_options cannot be combined with the deprecated {', '.join(sorted(legacy))}. "
            f"Pass the deprecated values inside synthesis_options instead "
            f"(truncation_cutoff is now entanglement_cutoff)."
        )

    if legacy:
        warnings.warn(
            f"{', '.join(sorted(legacy))} {'are' if len(legacy) > 1 else 'is'} deprecated; "
            f"pass synthesis_options instead (truncation_cutoff is now entanglement_cutoff). "
            f"The legacy parameters will be removed not earlier than in November 1st, 2026.",
            DeprecationWarning,
            # resolve -> loader -> graceful_api_errors_message wrapper -> caller
            stacklevel=4,
        )
        # Built from the frozen analytical baseline rather than the loader's current default,
        # so a deprecated call keeps producing the circuit it has always produced even after
        # that default moves to another method.
        baseline = _LEGACY_ANALYTICAL_DEFAULTS[dl_type]
        updates = {_LEGACY_SYNTHESIS_PARAM_MAP[name]: value for name, value in legacy.items()}
        return validate_synthesis_options({**baseline.model_dump(), **updates}).model_dump()

    if synthesis_options is None:
        return _DEFAULT_SYNTHESIS_OPTIONS[dl_type].model_dump()

    resolved = validate_synthesis_options(synthesis_options).model_dump()
    # Only the embedding has a feature density for the synthesis to match a layer width to;
    # every other loader has to say how wide its layers are.
    if resolved.get("bond_dim_layer", 2) is None and dl_type is not DataLoadingType.ENTANGLED_MANIFOLD_EMBEDDING:
        raise ValueError(
            f"bond_dim_layer=None sets the layer width to the feature density, which only "
            f"{DataLoadingType.ENTANGLED_MANIFOLD_EMBEDDING.value} has. {dl_type.value} needs an explicit bond_dim_layer."
        )
    return resolved


# What each loader synthesizes with when the caller asks for nothing. Distribution loading and
# the entangled manifold embedding build a single layer and never refine it; the rest build two
# and refine.
_DEFAULT_SYNTHESIS_OPTIONS: Dict[DataLoadingType, DataLoadingSynthesisOptions] = {
    DataLoadingType.DISTRIBUTION_LOADING: AnalyticalSynthesisOptions(num_layers=1, fine_tuning_iterations=0),
    DataLoadingType.MULTIVARIATE_DISTRIBUTION_LOADING: AnalyticalSynthesisOptions(num_layers=2, fine_tuning_iterations=20),
    DataLoadingType.VECTOR_LOADING: AnalyticalSynthesisOptions(num_layers=2, fine_tuning_iterations=20),
    DataLoadingType.BLOCK_VECTOR_LOADING: AnalyticalSynthesisOptions(num_layers=2, fine_tuning_iterations=20),
    # A feature occupies a bond of size `density`, so the embedding's layers have to be wide
    # enough to absorb one. `None` is the width that equals the `density` in use, which a call
    # deriving its `density` from `num_qubits` cannot name up front.
    DataLoadingType.ENTANGLED_MANIFOLD_EMBEDDING: AnalyticalSynthesisOptions(
        num_layers=1, bond_dim_layer=None, fine_tuning_iterations=0
    ),
    DataLoadingType.MPS_LOADING: AnalyticalSynthesisOptions(num_layers=2, fine_tuning_iterations=20),
    DataLoadingType.FUNCTION_LOADING: AnalyticalSynthesisOptions(num_layers=2, fine_tuning_iterations=20),
    DataLoadingType.FOURIER_LOADING: AnalyticalSynthesisOptions(num_layers=2, fine_tuning_iterations=20),
}

# What the deprecated num_layers / truncation_cutoff / fine_tuning_iterations resolve against.
# Frozen: it records the synthesis the loaders performed before the compilation method became
# selectable, so a deprecated call keeps producing the circuit it always has. Spelled out
# rather than derived from the table above, which is free to change.
_LEGACY_ANALYTICAL_DEFAULTS: Dict[DataLoadingType, AnalyticalSynthesisOptions] = {
    DataLoadingType.DISTRIBUTION_LOADING: AnalyticalSynthesisOptions(num_layers=1, fine_tuning_iterations=0),
    DataLoadingType.MULTIVARIATE_DISTRIBUTION_LOADING: AnalyticalSynthesisOptions(num_layers=1, fine_tuning_iterations=20),
    DataLoadingType.VECTOR_LOADING: AnalyticalSynthesisOptions(num_layers=2, fine_tuning_iterations=20),
    DataLoadingType.BLOCK_VECTOR_LOADING: AnalyticalSynthesisOptions(num_layers=2, fine_tuning_iterations=20),
    DataLoadingType.ENTANGLED_MANIFOLD_EMBEDDING: AnalyticalSynthesisOptions(num_layers=2, fine_tuning_iterations=20),
    DataLoadingType.MPS_LOADING: AnalyticalSynthesisOptions(num_layers=2, fine_tuning_iterations=20),
    DataLoadingType.FUNCTION_LOADING: AnalyticalSynthesisOptions(num_layers=2, fine_tuning_iterations=20),
    DataLoadingType.FOURIER_LOADING: AnalyticalSynthesisOptions(num_layers=2, fine_tuning_iterations=20),
}


class _DataLoadingParams(BaseModel):
    """Shared user-facing limits present in every data-loading circuit.

    Fields are optional: these models bound values, not presence, so a missing key is left to the
    backend. The synthesis parameters are bounded by the options model for their method rather
    than here, since which parameters are even legal depends on the method.
    """

    model_config = ConfigDict(extra="ignore")

    synthesis_options: Optional[DataLoadingSynthesisOptionsUnion] = None


class _TimeLimitedLoadingParams(_DataLoadingParams):
    """Loaders that accept a wall-clock budget for the synthesis."""

    max_time: Optional[float] = Field(default=None, ge=0, le=MAX_DATA_LOADING_TIME)


class _IntervalLoadingParams(_DataLoadingParams):
    """Loaders parametrized by a sampling interval.

    Both bounds are required: the loader signatures make them mandatory, so a missing one is a caller
    error rather than a value left to the backend.
    """

    interval_start: float
    interval_end: float

    @model_validator(mode="after")
    def _check_interval_width(self):
        if self.interval_end - self.interval_start < MIN_DL_INTERVAL_WIDTH:
            raise ValueError(f"Interval width must be at least {MIN_DL_INTERVAL_WIDTH}.")
        return self


class DistributionLoadingParams(_IntervalLoadingParams, _TimeLimitedLoadingParams):
    """User-facing limits for distribution loading."""

    loc: Optional[float] = None
    scale: Optional[float] = Field(default=None, gt=0)
    # Always populated by the loader signature, so an explicit None is a caller error.
    encoding: Literal["probability", "amplitude"] = "probability"


class MultivariateDistributionLoadingParams(_TimeLimitedLoadingParams):
    """User-facing limits for multivariate distribution loading.

    Only the scalar limits shared with the other loaders are enforced here. The dimension count,
    interval structure and copula argument rules are validated where the payload is built, because
    they depend on how the arguments relate to each other rather than on any single value's range.

    ``num_qubits`` in these parameters is a per-dimension count rather than the circuit size, and is
    left undeclared for the same reason as ``interval``.
    """

    encoding: Literal["probability", "amplitude"] = "probability"


class FunctionLoadingParams(_IntervalLoadingParams, _TimeLimitedLoadingParams):
    """User-facing limits for function loading."""


class VectorLoadingParams(_TimeLimitedLoadingParams):
    """User-facing limits for vector loading (length is checked client-side)."""


class BlockVectorLoadingParams(_TimeLimitedLoadingParams):
    """User-facing limits for block vector loading (block splitting is validated on the backend)."""

    # An int is an exact count of overlapping indices; a float is a fraction of a block, so its range is [0, 1).
    overlap: Optional[Union[int, float]] = Field(default=None, ge=0)

    @field_validator("overlap")
    @classmethod
    def _check_fractional_overlap(cls, value):
        if isinstance(value, float) and value >= 1:
            raise ValueError("Fractional overlap must be a float in [0, 1).")
        return value


class EntangledManifoldEmbeddingParams(_TimeLimitedLoadingParams):
    """User-facing limits for entangled manifold embedding."""

    density: Optional[int] = Field(default=None, ge=1, le=MAX_DL_EME_DENSITY)


class MpsLoadingParams(_TimeLimitedLoadingParams):
    """User-facing limits for MPS loading (the MPS itself is validated on the backend)."""

    # Every permutation of the left/physical/right tensor axes.
    shape: Optional[Literal["lpr", "lrp", "plr", "prl", "rlp", "rpl"]] = None


class FourierLoadingParams(_TimeLimitedLoadingParams):
    """User-facing limits for fourier loading.

    num_qubits and min_freqs are per-dimension and long_range is a plain flag; all three are validated
    where the payload is built, because their rules depend on the coefficient array rather than on any
    single value's range. They are therefore left undeclared here, as in the multivariate loader.
    """


# Cap on the size of the generated circuit; MAX_DL_QUBITS applies to the types absent from here.
_DL_MAX_CIRCUIT_QUBITS: Dict[DataLoadingType, int] = {
    DataLoadingType.VECTOR_LOADING: MAX_DL_VECTOR_QUBITS,
}


_DATA_LOADING_PARAM_MODELS: Dict[DataLoadingType, type[BaseModel]] = {
    DataLoadingType.DISTRIBUTION_LOADING: DistributionLoadingParams,
    DataLoadingType.MULTIVARIATE_DISTRIBUTION_LOADING: MultivariateDistributionLoadingParams,
    DataLoadingType.VECTOR_LOADING: VectorLoadingParams,
    DataLoadingType.BLOCK_VECTOR_LOADING: BlockVectorLoadingParams,
    DataLoadingType.ENTANGLED_MANIFOLD_EMBEDDING: EntangledManifoldEmbeddingParams,
    DataLoadingType.MPS_LOADING: MpsLoadingParams,
    DataLoadingType.FUNCTION_LOADING: FunctionLoadingParams,
    DataLoadingType.FOURIER_LOADING: FourierLoadingParams,
}


class DataLoadingSubmitModel(BaseModel):
    """Data Loading payload data model."""

    experiment_id: Optional[str] = ""  # not used in data_loading_estimates()
    name: Annotated[str, Field(max_length=200)] = ""  # not used in data_loading_estimates()
    description: Optional[Annotated[str, Field(max_length=1024)]] = ""
    parameters: dict
    num_qubits: Optional[int] = Field(
        default=None,
        ge=1,
        le=MAX_DL_QUBITS,
        description=(
            "Size of the circuit to generate. Requested value only: the API replaces it with the real circuit size once "
            "the circuit exists. Left unset by the loaders that derive the size from their input (block vector, MPS)."
        ),
    )
    distribution_name: Optional[str] = None  # used in distribution loading and multivariate distribution loading
    dl_type: str = ""  # loading request

    @model_validator(mode="after")
    def _validate_job_limits(self):
        try:
            dl_type = DataLoadingType(self.dl_type)
        except ValueError:
            return self

        max_qubits = _DL_MAX_CIRCUIT_QUBITS.get(dl_type, MAX_DL_QUBITS)
        if self.num_qubits is not None and self.num_qubits > max_qubits:
            raise ValueError(f"{dl_type.value} supports at most {max_qubits} qubits, but got {self.num_qubits}.")

        params_model = _DATA_LOADING_PARAM_MODELS.get(dl_type)
        if params_model is None:
            return self
        validated = params_model.model_validate(self.parameters)

        # Write validated values back so the payload carries the declared types (an int `num_layers`,
        # a float rather than a numpy scalar). Only supplied top-level keys are touched: an omitted
        # parameter must not pick up a model default. A nested model such as `synthesis_options` is
        # written back whole, its own defaults filled in, so a caller building this payload directly
        # should pass complete nested dicts.
        coerced = validated.model_dump()
        for key in self.parameters:
            if key in coerced:
                self.parameters[key] = coerced[key]
        return self


class DataLoadingJobModel(BaseJobModel):
    """
    Data Loading Job (running on Haiqu backend).
    """

    # Distribution parameters
    num_qubits: Optional[int]
    distribution_name: Optional[str] = None
    parameters: dict
    dl_type: DataLoadingType

    # Populated after job finishes
    circuit_id: Optional[str] = None
    fidelity: Optional[float] = None

    def retrieve_status(self) -> JobStatus:
        """
        Query backend for the job status.
        """
        response = cast(DataLoadingJobModel, self._retrieve_status())
        self.circuit_id = response.circuit_id
        self.fidelity = response.fidelity
        self.num_qubits = response.num_qubits

        return self.status

    def progress(self):
        """
        Display the progress widget, stream logs from the job.
        """
        # split the DL type by upper case words, adds a space between them
        dl_type_words = "".join([(" " + s if s.isupper() else s) for s in self.dl_type.value]).strip()
        dl_type_words = dl_type_words.upper()
        widget_title = f"{dl_type_words} JOB PROGRESS"
        self._progress(widget_title)

    def result(self) -> gates.HaiquCircuitGate | None:
        """
        Return job result - HaiquCircuitGate or None if interrupted.
        Block and wait for the job to complete.

        Job's `info` field contains additional information (not every field may be present):
            * fidelity - (global) quantum state fidelity between a state, produced by the data loading circuit, and the
                         desired ideal state
            * num_blocks - equal to the number of blocks in the `block_vector_loading`
            * num_qubits_per_block - number of qubits each encoding block takes in the `block_vector_loading`
            * block_norms - norms of the encoded blocks in the `block_vector_loading`
            * fidelity_per_block - quantum state fidelity of the each block's data loading in the `block_vector_loading`
            * mean_fidelity - average quantum state fidelity over all block's data loading in the `block_vector_loading`
            * global_fidelity - global quantum state fidelity of the `block_vector_loading`
            * num_qubits_per_dimension - number of output qubits each dimension takes in the `fourier_loading`.
                                         Reshaping the statevector by these sizes recovers the encoded array
        """
        super().result()

        return gates.HaiquCircuitGate(circuit_id=self.circuit_id, num_qubits=self.num_qubits)


class DataLoadingEstimatesModel(BaseModel):
    estimated_time: float
    estimated_cost: float

    def draw(self, help: bool = False):
        """
        Render widget with the estimates for Haiqu/Jupyter Lab.

        Returns:
            str: Jupyter Lab Widget.
        """
        from haiqu.sdk.wiz.jupyter import draw_data_loading_estimates

        return draw_data_loading_estimates(data=self, help=help)


class StateCompressionEstimatesSubmitModel(BaseModel):
    """
    Data models to use in the Compression estimates request.
    """

    num_qubits: int = Field(ge=1, le=MAX_COMPRESSION_QUBITS, description="Number of qubits (must be >= 1)")
    parameters: dict


class StateCompressionEstimatesModel(DataLoadingEstimatesModel):
    """
    Data models to use in the Compression estimates response.
    """

    def draw(self, help: bool = False):
        """
        Render widget with the estimates for Haiqu/Jupyter Lab.

        Returns:
            str: Jupyter Lab Widget.
        """
        from haiqu.sdk.wiz.jupyter import compression_estimates

        return compression_estimates(data=self, help=help)


PauliBasisStr = Annotated[
    str,
    Field(
        min_length=1,
        pattern=r"^[XYZ]+$",
        description="Per-qubit Pauli readout basis, Qiskit little-endian (use 'Z' for an unrotated qubit).",
    ),
]


# ---------------------------------------------------------------------------
# Tomography
# ---------------------------------------------------------------------------

Bitstring = Annotated[
    str,
    Field(min_length=1, pattern=r"^[01]+$", description="Measured outcome, MSB-first (rightmost character is qubit 0)."),
]

# One entry per spatial axis. `strict` on the integer counts keeps a boolean from being coerced to 1.
_AxisQubits = Annotated[int, Field(strict=True, ge=1, le=MAX_TOMOGRAPHY_AXIS_QUBITS)]
_AxisBasisCount = Annotated[int, Field(strict=True, ge=1)]
# A family name, or the axis' own basis functions as expressions in `x`.
_AxisBasisFunctions = Union[str, List[Annotated[str, Field(min_length=1, max_length=MAX_MATH_EXPRESSION_LENGTH)]]]
_AxisInterval = Tuple[float, float]


class TomographyType(enum.Enum):
    """Class for `tomography_type`."""

    VARIATIONAL_FUNCTION = "VariationalFunction"


class VariationalFunctionParams(BaseModel):
    """`parameters` for `TomographyType.VARIATIONAL_FUNCTION`.

    The fit settings, without the measurements themselves; those travel in
    :class:`VariationalFunctionData`. Every per-axis field is a list with one entry per spatial
    axis. The SDK expands the shorthand a caller may use (a single family name, one shared
    interval) before submitting. ``interval`` is ``None`` when the register's points are given
    explicitly by :attr:`VariationalFunctionData.grid`.
    """

    model_config = ConfigDict(extra="forbid")

    num_qubits: List[_AxisQubits] = Field(min_length=1)
    m: List[_AxisBasisCount] = Field(min_length=1)
    basis_functions: List[_AxisBasisFunctions] = Field(min_length=1)
    interval: Optional[List[_AxisInterval]] = Field(default=None, min_length=1)
    num_restarts: int = Field(default=3, ge=0, le=100)
    initial_coefficients: Optional[list] = None

    @field_validator("initial_coefficients", mode="before")
    @classmethod
    def _check_initial_coefficients(cls, coefficients, info: ValidationInfo):
        """Accept finite real numbers in an array of shape ``m``, and carry them as nested lists of floats.

        The shape is left unchecked when ``m`` itself is invalid, as that error is reported on its own.
        """
        if coefficients is None:
            return None
        m = info.data.get("m")
        expected = f"shape {tuple(m)}" if m is not None else "a rectangular shape"
        try:
            array = np.asarray(coefficients)
        except ValueError:
            raise ValueError(f"initial_coefficients must have {expected}, but its rows differ in length") from None
        if array.dtype.kind not in "iuf":
            raise ValueError(f"initial_coefficients must hold real numbers, but its values are of type {array.dtype}")
        if m is not None and array.shape != tuple(m):
            raise ValueError(
                f"initial_coefficients must have {expected}, one entry per basis function on each axis, "
                f"as the coefficients of a result, but its shape is {array.shape}"
            )
        if not np.all(np.isfinite(array)):
            raise ValueError("initial_coefficients must be finite")
        return array.astype(float).tolist()

    @model_validator(mode="after")
    def _check_axes(self):
        """Check that the per-axis lists agree with each other."""
        num_axes = len(self.num_qubits)
        for name in ("m", "basis_functions", "interval"):
            value = getattr(self, name)
            if value is not None and len(value) != num_axes:
                raise ValueError(f"{name} has {len(value)} entries but num_qubits declares {num_axes} axes")

        for axis, (size, basis_functions, qubits) in enumerate(zip(self.m, self.basis_functions, self.num_qubits)):
            if isinstance(basis_functions, str):
                try:
                    check_family(basis_functions)
                except ValueError as exc:
                    raise ValueError(f"axis {axis}: {exc}") from exc
            elif not basis_functions:
                raise ValueError(f"axis {axis}: basis is empty")
            elif size > len(basis_functions):
                raise ValueError(f"axis {axis}: m={size} exceeds the {len(basis_functions)} basis functions supplied")
            if size > 2**qubits:
                raise ValueError(f"axis {axis}: m={size} exceeds its {2**qubits} grid points, so the fit is not determined")
        for axis, (low, high) in enumerate(self.interval or []):
            if not (math.isfinite(low) and math.isfinite(high) and high > low):
                raise ValueError(f"axis {axis}: interval ({low}, {high}) must be finite and increasing")
        return self


class VariationalFunctionData(BaseModel):
    """`data` for `TomographyType.VARIATIONAL_FUNCTION`.

    The measurements the fit consumes, kept apart from `parameters` because they are far larger
    and are never echoed back when a job is read. An optional custom `grid` travels here for the
    same reason: it gives the coordinates of every register point, as the array of shape
    ``(2**num_qubits[0], ..., 2**num_qubits[-1], num_axes)`` flattened in C order.
    """

    model_config = ConfigDict(extra="forbid")

    distributions: Dict[PauliBasisStr, Dict[Bitstring, float]] = Field(min_length=1)
    grid: Optional[List[float]] = None

    @field_validator("grid")
    @classmethod
    def _check_grid(cls, grid):
        """Reject non-finite coordinates, which no basis function can be evaluated at."""
        if grid is not None and not np.all(np.isfinite(grid)):
            raise ValueError("grid coordinates must be finite")
        return grid

    @field_validator("distributions")
    @classmethod
    def _check_distributions(cls, distributions):
        """Reject what the fit would reject, but locally and with the reason."""
        width = len(next(iter(distributions)))
        for basis, dist in distributions.items():
            if len(basis) != width:
                raise ValueError(f"basis {basis!r} covers {len(basis)} qubits, expected {width}")
            rotated = [pauli for pauli in basis if pauli != "Z"]
            if len(rotated) > 1 or (rotated and rotated[0] != "X"):
                raise ValueError(
                    f"basis {basis!r} is not supported: use the unrotated basis and bases rotating exactly one qubit to X"
                )
            if not dist:
                raise ValueError(f"basis {basis!r} has an empty distribution")
            total = 0.0
            for bitstring, probability in dist.items():
                if len(bitstring) != width:
                    raise ValueError(f"bitstring {bitstring!r} has length {len(bitstring)}, expected {width}")
                if not math.isfinite(probability):
                    raise ValueError(f"basis {basis!r} has a non-finite value for {bitstring!r}")
                if probability < 0:
                    raise ValueError(
                        f"basis {basis!r} has a negative value {probability:.6g} for {bitstring!r}; values must be "
                        "non-negative weights such as probabilities or shot counts. Project the distribution onto "
                        "the nearest probability distribution, or clip negative values to 0, and resubmit."
                    )
                total += probability
            # Any positive total is accepted: each basis is normalized before the fit.
            if total <= 0:
                raise ValueError(f"basis {basis!r} sums to {total}, which is not positive")
        if "Z" * width not in distributions:
            raise ValueError("distributions must include the unrotated (all-Z) basis")
        return distributions


class VariationalFunctionSubmission(BaseModel):
    """The two halves of a variational-function submission, checked against each other."""

    parameters: VariationalFunctionParams
    data: VariationalFunctionData

    @model_validator(mode="after")
    def _check_register(self):
        """Check that the axes account for exactly the qubits the measurements cover, on one kind of grid."""
        width = len(next(iter(self.data.distributions)))
        if sum(self.parameters.num_qubits) != width:
            raise ValueError(f"distributions cover {width} qubits but num_qubits sums to {sum(self.parameters.num_qubits)}")

        grid = self.data.grid
        if (self.parameters.interval is None) == (grid is None):
            raise ValueError("give exactly one of `interval`, for a uniform grid, or `grid`, for explicit point coordinates")
        if grid is not None:
            num_points = 2**width
            if num_points > MAX_TOMOGRAPHY_GRID_POINTS:
                raise ValueError(
                    f"a custom grid on {width} qubits holds {num_points} points, above the limit of "
                    f"{MAX_TOMOGRAPHY_GRID_POINTS} points"
                )
            num_axes = len(self.parameters.num_qubits)
            if len(grid) != num_points * num_axes:
                raise ValueError(
                    f"grid holds {len(grid)} values, but {num_points} points with {num_axes} coordinate(s) each "
                    f"need {num_points * num_axes}"
                )
        return self


READOUT_BASES_DESCRIPTION = (
    "Per-qubit Pauli readout bases, Qiskit little-endian, e.g. ['XXXX', 'ZZZZ', 'XZYZ'] "
    "(basis[-1] applies to qubit 0). One distribution is returned per basis per circuit, nested "
    "[circuit][basis][parameter]. Mutually exclusive with `observables`."
)


class HybridSubmitModel(BaseModel):
    """Hybrid submit payload data model."""

    experiment_id: str

    name: Optional[Annotated[str, Field(max_length=200)]] = ""
    description: Optional[Annotated[str, Field(max_length=1024)]] = ""

    program: HybridProgram

    circuit_ids: Annotated[list[str], Field(min_length=1)]
    shots: Annotated[int, Field(ge=1)] = 1000
    parameters: Optional[list] = None
    observables: Optional[List[List[Tuple[List[str], List[float]]]]] = None
    readout_bases: Optional[List[PauliBasisStr]] = Field(default=None, description=READOUT_BASES_DESCRIPTION)

    device_credentials: dict[str, Optional[str]] = {}
    dry_run: bool = False


def _to_statevector(state) -> np.ndarray:
    """Rebuild one statevector from the two real halves it travels as."""
    real, imaginary = state
    return np.array(real) + 1.0j * np.array(imaginary)


class ExecutionResultsMixin:
    """Result accessors shared by the jobs that run circuits."""

    def _returns_distributions(self) -> bool:
        """Whether the job's results are measured distributions, rather than statevectors or circuits."""
        return True

    @property
    def estimated_qpu_cost(self) -> Optional[dict]:
        """
        Return the estimated QPU cost for the job, based on circuit depth,
        shot count, and device rep delay.

        Returns:
            dict or None: ``{"native": {"amount": <seconds>, "unit": "s"},
            "converted": {"amount": <dollars>, "unit": "USD"}}``

        Warning:
            This property blocks the current CPU thread until the job reaches a
            terminal state (Done/Error), similarly to ``result()``. Use ``retrieve_status()``
            to first check the state of the job to omit the prolonged thread blockade.
        """
        self.result()

        return self.estimated_qpu_cost_

    @property
    def qpu_cost(self) -> Optional[dict]:
        """
        Actual QPU cost after execution. Pricing varies by vendor
        (e.g. time-based for IBM, shot-based for AWS).
        Returns None if there is no QPU cost (e.g. simulator execution).

        Returns:
            dict or None: ``{"native": {"amount": <float>, "unit": "<vendor_unit>"},
            "converted": {"amount": <dollars>, "unit": "USD"}}``

        Warning:
            This property blocks the current CPU thread until the job reaches a
            terminal state (Done/Error), similarly to ``result()``. Use ``retrieve_status()``
            to first check the state of the job to omit the prolonged thread blockade.
        """
        self.result()

        if self.info is None:
            return None
        return self.info.get("qpu_cost")

    @property
    def uncertainty(self) -> Optional[list]:
        """
        Shot-noise uncertainties for an execution with observables.

        Nested exactly like :meth:`result`, so ``uncertainty[i][j]`` is the uncertainty of
        ``result()[i][j]``. Returns None for runs without observables, which return
        distributions rather than estimated values.

        Returns:
            list or None: Uncertainties, nested as ``result()``, or None if unavailable.

        Warning:
            This property blocks the current CPU thread until the job reaches a
            terminal state (Done/Error), similarly to ``result()``. Use ``retrieve_status()``
            to first check the state of the job to omit the prolonged thread blockade.
        """
        self.result()

        if self.info is None:
            return None
        return self.info.get("uncertainty")

    def result_by_observable(self) -> Optional[list]:
        """
        Return results paired with the observable that produced them.

        Saves indexing ``result()`` by position and decoding ``observables`` by hand. Each
        observable is returned as a :class:`~qiskit.quantum_info.SparsePauliOp`, since an
        observable is generally a multi-term operator rather than a single Pauli string.

        Returns:
            list or None: One list per circuit of ``(observable, value, uncertainty)`` tuples,
            where ``value`` is a float without a parameter sweep and a list of floats with one.
            ``uncertainty`` is None when the job carries none. None if the job has no observables,
            or no results, as after a dry run.

        Warning:
            This method blocks the current CPU thread until the job reaches a
            terminal state (Done/Error), similarly to ``result()``. Use ``retrieve_status()``
            to first check the state of the job to omit the prolonged thread blockade.
        """
        results = self.result()

        if not self.observables or not results:
            return None

        uncertainties = self.uncertainty
        paired = []
        for circuit_index, circuit_observables in enumerate(self.observables):
            circuit_results = results[circuit_index]
            circuit_uncertainties = uncertainties[circuit_index] if uncertainties is not None else None
            paired.append(
                [
                    (
                        tuple_to_sparse_op(observable),
                        circuit_results[observable_index],
                        circuit_uncertainties[observable_index] if circuit_uncertainties is not None else None,
                    )
                    for observable_index, observable in enumerate(circuit_observables)
                ]
            )
        return paired

    def result_by_basis(self) -> Optional[list]:
        """
        Return results keyed by the readout basis that produced them.

        Saves indexing ``result()`` by position. Keys are safe because duplicate readout bases
        are rejected at submission. A job run without readout bases was read out in the
        computational basis, so each circuit's distribution is keyed by ``"Z" * num_qubits``,
        exactly as if ``readout_bases=["Z" * num_qubits]`` had been passed.

        Returns:
            list or None: One dict per circuit mapping a basis string to its distribution
            (or to the list of distributions of the parameter sweep, if there is one).
            None if the job has observables, or exactly simulates or synthesizes its circuits,
            since none of these return distributions, or if it has no results, as after a dry run.

        Warning:
            This method blocks the current CPU thread until the job reaches a
            terminal state (Done/Error), similarly to ``result()``. Use ``retrieve_status()``
            to first check the state of the job to omit the prolonged thread blockade.
        """
        results = self.result()

        if not results or self.observables or not self._returns_distributions():
            return None

        if self.readout_bases:
            return [dict(zip(self.readout_bases, circuit_results)) for circuit_results in results]

        def _distribution_width(circuit_result) -> int:
            """Number of measured qubits, read off the bitstrings of a distribution or of a parameter sweep of them."""
            distributions = circuit_result if isinstance(circuit_result, list) else [circuit_result]
            for distribution in distributions:
                for bitstring in distribution:
                    return len(bitstring)
            raise ValueError("Cannot infer the number of qubits from a result with no measured bitstrings.")

        return [{"Z" * _distribution_width(circuit_result): circuit_result} for circuit_result in results]

    def to_json(self, path: Optional[str] = None):
        """
        Save job results to a JSON file."""

        if path is None:
            path = f"results_{self.id}.json"

        data = {
            "job_id": self.id,
            "status": self.status.value,
            "logs": self.logs,
            "results": self.quantum_results,
        }

        with open(path, "w") as f:
            json.dump(data, f)


class HybridJobModel(ExecutionResultsMixin, BaseJobModel):
    """
    Hybrid Job (running on Haiqu backend).
    """

    program: HybridProgram

    input_circuit_ids: list[str]
    shots: int
    parameters: Optional[list] = None
    observables: Optional[List[List[Tuple[List[str], List[float]]]]] = None
    readout_bases: Optional[List[str]] = None

    # device_credentials omitted
    dry_run: bool

    # Populated after job finishes
    quantum_results: Optional[list] = None
    estimated_qpu_cost_: Annotated[Optional[dict], Field(alias="estimated_qpu_cost")] = None

    def retrieve_status(self) -> JobStatus:
        """
        Query backend for the job status.
        """
        response = cast(HybridJobModel, self._retrieve_status())
        self.quantum_results = response.quantum_results
        self.estimated_qpu_cost_ = response.estimated_qpu_cost_

        return self.status

    def progress(self):
        """
        Display the progress widget, stream logs from the job.
        """
        self._progress("HYBRID JOB PROGRESS")

    def result(self) -> Union[list, None]:
        """
        Block and wait for the job to complete, then return the results.

        Raises an exception if the job failed, with the logs attached.

        Returns:
            list: Results of the job unless interrupted or failed.

            A program ending in a :class:`~haiqu.sdk.hybrid.layers.DeviceLayer` returns a nested
            list ordered by circuits, then observables or readout bases, then parameters:

            * Without observables: measurement distributions (``dict[str, float]``) in Qiskit
              bit-order, one per circuit, or ``[circuit][parameter]`` with a parameter sweep.
            * With observables: expectation values, indexed ``[circuit][observable]``, or
              ``[circuit][observable][parameter]`` with a parameter sweep.
            * With readout bases: distributions, indexed ``[circuit][basis]``, or
              ``[circuit][basis][parameter]`` with a parameter sweep.

            Use :meth:`result_by_observable` or :meth:`result_by_basis` to get results already
            paired with the observable or readout basis that produced them, and :attr:`uncertainty`
            for the shot-noise uncertainty of each expectation value.

            A program with a :class:`~haiqu.sdk.hybrid.layers.DFSEncodingLayer` reports its
            distributions over the logical qubits; see :attr:`dfs_discard_fraction` and
            :attr:`swap_dd_coverage` for what its encoding layers report alongside.

            A program ending in a :class:`~haiqu.sdk.hybrid.layers.StatevectorLayer`
            returns complex-valued statevectors (numpy arrays), each of length
            ``2 ** num_qubits`` in standard Qiskit ordering (rightmost bit = qubit 0):
            one per input circuit, or a 2D list ``[circuit][parameter]`` when the job
            sweeps parameters.

            A program ending in a :class:`~haiqu.sdk.hybrid.layers.CliffordTSynthesisLayer`
            returns the synthesized circuits, as :class:`CircuitModel` objects logged to the
            job's experiment: one per input circuit, in input order. It also reports on the
            synthesis in ``job.info["clifford_t_synthesis"]``: a list with one dict per input
            circuit, in input order, holding the ``input_circuit_id``, the
            ``synthesized_circuit_id`` and the synthesis ``information`` described in
            :meth:`~haiqu.sdk.quantum_haiqu.Haiqu.clifford_t_synthesis`.

            A program ending in a :class:`~haiqu.sdk.hybrid.layers.QECSamplerLayer` returns one
            distribution per input circuit over the logical circuit's classical bits: the decoded
            counts divided by the shots. See :attr:`qec_results` for the counts themselves and the
            logical error rate.
        """
        super().result()

        if self.quantum_results is not None and self._is_statevector_program():
            if self.parameters is None:
                return [_to_statevector(state) for state in self.quantum_results]
            return [[_to_statevector(state) for state in circuit] for circuit in self.quantum_results]
        if self.quantum_results is not None and self._is_synthesis_program():
            return [self._client.get_circuit(circuit_id=circuit_id) for circuit_id in self.quantum_results]
        return self.quantum_results

    def _is_statevector_program(self) -> bool:
        """Whether the program ends in exact simulation, which returns amplitudes."""
        return any(isinstance(layer, hybrid_layers.StatevectorLayer) for layer in self.program.layers)

    def _is_synthesis_program(self) -> bool:
        """Whether the program ends in Clifford+T synthesis, whose circuits come back as circuit IDs."""
        return any(isinstance(layer, hybrid_layers.CliffordTSynthesisLayer) for layer in self.program.layers)

    def _returns_distributions(self) -> bool:
        """Whether the job's results are measured distributions, rather than statevectors or circuits."""
        return not (self._is_statevector_program() or self._is_synthesis_program())

    @property
    def circuit_ids(self) -> list[str]:
        """IDs of the job's input circuits; the same as ``input_circuit_ids``."""
        return self.input_circuit_ids

    def draw(self, help: bool = False):
        """
        Render the execution flow graph for this job.

        Shows the processing pipeline from input to the target device, including packing,
        transpilation, readout bases, mitigation and observable stages where the program has them.

        Args:
            help (bool): If ``True``, add a legend explaining each stage. Defaults to ``False``.

        Returns:
            IPython display object with the rendered widget.

        Raises:
            NotImplementedError: If the program has a layer the graph cannot show, such as a
                :class:`~haiqu.sdk.hybrid.layers.StatevectorLayer`, an encoding layer or one of the
                finer-grained mitigation layers.
        """
        from haiqu.sdk.wiz.jupyter import draw_run_job

        program_layers = self.program.layers

        unsupported = [type(layer).__name__ for layer in program_layers if not isinstance(layer, HYBRIDJOB_DRAWABLE_LAYERS)]
        if unsupported:
            raise NotImplementedError(f"Drawing is not supported for programs with these layers: {', '.join(unsupported)}.")

        def find(layer_types):
            return next((layer for layer in program_layers if isinstance(layer, layer_types)), None)

        # Every drawable program ends in a device layer.
        device_id = find(hybrid_layers.DeviceLayer).device_id

        mitigation = find((hybrid_layers.EstimatorLayer, hybrid_layers.DistributionMitigationLayer))
        mitigation_flags = {"uses_mitigation": False}
        if mitigation is not None:
            mitigation_flags = {
                "uses_mitigation": mitigation.mitigation_enabled,
                "use_advanced": mitigation.advanced_mitigation,
                "use_noise_tailoring": mitigation.noise_tailoring,
                "use_dd": mitigation.dynamical_decoupling,
                "use_readout": mitigation.readout_mitigation,
            }

        uses_transpilation = find(hybrid_layers.TranspilationLayer) is not None
        if uses_transpilation:
            # Pre-transpiled circuits skip the transpilation layer.
            circuit_models = [self._client.get_circuit(circuit_id=cid) for cid in self.input_circuit_ids]
            all_pre_transpiled = bool(circuit_models) and all(cm.transpilation_target is not None for cm in circuit_models)
            uses_transpilation = not all_pre_transpiled

        try:
            device_label = self._client.get_device(device_id).name
        except Exception:
            device_label = device_id

        return draw_run_job(
            **mitigation_flags,
            device_id=device_label,
            uses_observables=bool(self.observables),
            uses_packing=find(hybrid_layers.PackingLayer) is not None,
            uses_transpilation=uses_transpilation,
            uses_readout_bases=bool(self.readout_bases),
            help=help,
        )

    @property
    def dfs_discard_fraction(self) -> Optional[list]:
        """
        Fraction of shots discarded by the DFS encoding's postselection, nested like ``result()``
        for distribution jobs (circuits, then parameters). ``None`` unless the program has a
        ``DFSEncodingLayer`` with ``postselect=True`` and the job returns distributions.

        Warning:
            This property blocks the current CPU thread until the job reaches a
            terminal state (Done/Error), similarly to ``result()``. Use ``retrieve_status()``
            to first check the state of the job to omit the prolonged thread blockade.
        """
        self.result()

        if self.info is None:
            return None
        return self.info.get("dfs_discard_fraction")

    @property
    def swap_dd_coverage(self) -> Optional[list]:
        """
        How many encoded qubits swap dynamical decoupling protected, as ``[protected, total]`` per
        circuit (and per parameter set), nested like ``result()``. ``None`` unless the program has a
        ``SwapDDLayer`` and the job returns distributions.

        Warning:
            This property blocks the current CPU thread until the job reaches a
            terminal state (Done/Error), similarly to ``result()``.
        """
        self.result()

        if self.info is None:
            return None
        return self.info.get("swap_dd_coverage")

    @property
    def qec_results(self) -> Optional[list["QECRunResultModel"]]:
        """
        Decoded results of a program ending in a ``QECSamplerLayer``: one
        :class:`QECRunResultModel` per input circuit, in input order, with the decoded counts, the
        logical error rate and the decoder used, as ``haiqu.qec_run`` reports them. ``None`` for any
        other program.

        Warning:
            This property blocks the current CPU thread until the job reaches a
            terminal state (Done/Error), similarly to ``result()``.
        """
        self.result()

        if self.info is None or self.info.get("qec_results") is None:
            return None
        return [QECRunResultModel.model_validate(result) for result in self.info["qec_results"]]

    @property
    def pre_device_pipeline_time(self) -> Optional[float]:
        """
        Wall-clock seconds to run hybrid program layers up to (but not including)
        the layer that produces the results -- the device layer, or the statevector
        layer where the program simulates exactly.

        Covers classical work in those layers, such as transpilation, mitigation
        ordering, and observable processing. Populated for both full runs and
        ``dry_run=True`` jobs.

        Returns:
            float or None: Duration in seconds of the hybrid pipeline preceding
            that layer.

        Warning:
            This property blocks the current CPU thread until the job reaches a
            terminal state (Done/Error), similarly to ``result()``. Use ``retrieve_status()``
            to first check the state of the job to omit the prolonged thread blockade.
        """
        self.result()

        if self.info is None:
            return None
        return self.info.get("pre_device_pipeline_time")


class RunSubmitModel(BaseModel):
    """Run submit payload data model.

    :meth:`Haiqu.run` no longer builds this: it submits a :class:`HybridProgram` instead. It is
    the request that the deprecated ``haiqu.legacy.run`` sends, as :meth:`Haiqu.run` did before
    it returned a :class:`HybridJobModel`.
    """

    experiment_id: str
    circuit_ids: Optional[list] = []
    parameters: Optional[list] = None
    shots: int = Field(ge=1, description="Number of measurement shots (must be >= 1)", default=1024)
    observables: Optional[List[List[Tuple[List[str], List[float]]]]] = None
    readout_bases: Optional[List[PauliBasisStr]] = Field(default=None, description=READOUT_BASES_DESCRIPTION)
    device_id: Optional[Annotated[str, Field(max_length=200)]] = ""
    options: Optional[dict] = {}
    use_mitigation: Optional[bool] = False
    name: Optional[Annotated[str, Field(max_length=200)]] = ""
    description: Optional[Annotated[str, Field(max_length=1024)]] = ""
    dry_run: Optional[bool] = False
    run_type: Optional[str] = RunJobType.DEVICE_RUN.value


class RunJobModel(ExecutionResultsMixin, BaseJobModel):
    """
    Run Job (running on Haiqu backend).
    """

    # Run parameters
    circuit_ids: list
    parameters: Optional[list] = None
    shots: int
    observables: Optional[List[List[Tuple[List[str], List[float]]]]] = None
    readout_bases: Optional[List[str]] = None
    device_id: str
    options: dict
    use_mitigation: Optional[bool]
    dry_run: bool
    run_type: RunJobType

    # Populated after job finishes
    quantum_results: Optional[list] = None
    estimated_qpu_cost_: Optional[dict] = Field(default=None, alias="estimated_qpu_cost")

    def retrieve_status(self) -> JobStatus:
        """
        Query backend for the job status.
        """
        response = cast(RunJobModel, self._retrieve_status())
        self.quantum_results = response.quantum_results
        self.estimated_qpu_cost_ = response.estimated_qpu_cost_

        return self.status

    def _returns_distributions(self) -> bool:
        """Whether the job's results are measured distributions, rather than statevectors."""
        return self.run_type != RunJobType.STATEVECTOR_RUN

    def progress(self):
        """
        Display the progress widget, stream logs from the job.
        """
        run_type_words = "".join([(" " + s if s.isupper() else s) for s in self.run_type.value]).strip()
        run_type_words = run_type_words.upper()
        widget_title = f"{run_type_words} JOB PROGRESS"
        self._progress(widget_title)

    def result(self) -> Union[list, None]:
        """
        Return job result - results or None if interrupted.
        Block and wait for the job to complete.
        Raises an exception if the job failed with logs attached.
        Returns:
            list: Results of the job unless interrupted or failed.
            - Without observables: 2D list of quasi-probabilities [[dist1, dist2, ...], [dist1, dist2, ...]]
            - With observables:
                * With parameters: 3D list [circuit][observable][parameter]
                * Without parameters: 2D list [circuit][observable]
            - With readout bases (readout bases occupy the same axis as observables):
                * With parameters: 3D list [circuit][basis][parameter] of quasi-probabilities
                * Without parameters: 2D list [circuit][basis] of quasi-probabilities
            - Exact statevectors for `statevector_run` execution

        Use :meth:`result_by_observable` or :meth:`result_by_basis` to get results already paired
        with the observable or readout basis that produced them, instead of indexing by position.

        Job's `info` field contains additional information (not every field may be present):
            * uncertainty - list of uncertainties for execution with observables
        """
        super().result()

        if self.run_type == RunJobType.DEVICE_RUN:
            return self.quantum_results
        elif self.run_type == RunJobType.STATEVECTOR_RUN:
            return [np.array(sv_real) + 1.0j * np.array(sv_imag) for (sv_real, sv_imag) in self.quantum_results]
        else:
            raise ValueError(f"Unrecognized run type: {self.run_type}")

    def draw(self, help: bool = False):
        """
        Render the execution flow graph for this run job.

        Shows the processing pipeline from input to the target device,
        including packing, mitigation, transpilation, and observable stages where applicable.

        Args:
            help (bool): If ``True``, add a legend explaining each stage. Defaults to ``False``.

        Returns:
            IPython display object with the rendered widget.
        """
        from haiqu.sdk.wiz.jupyter import draw_run_job

        options = self.options or {}

        skip_transpilation = options.get("skip_transpilation", False)
        if skip_transpilation:
            uses_transpilation = False
        else:
            circuit_models = [self._client.get_circuit(circuit_id=cid) for cid in self.circuit_ids]
            all_pre_transpiled = bool(circuit_models) and all(cm.transpilation_target is not None for cm in circuit_models)
            uses_transpilation = not all_pre_transpiled

        uses_observables = bool(self.observables)
        uses_mitigation = bool(self.use_mitigation)
        uses_packing = bool(options.get("use_packing", False))
        emo = options.get("error_mitigation_options") or {}

        try:
            device_label = self._client.get_device(self.device_id).name
        except Exception:
            device_label = self.device_id

        return draw_run_job(
            device_id=device_label,
            uses_observables=uses_observables,
            uses_mitigation=uses_mitigation,
            uses_packing=uses_packing,
            uses_transpilation=uses_transpilation,
            use_advanced=emo.get("advanced_mitigation", True),
            use_noise_tailoring=emo.get("noise_tailoring", False),
            use_dd=emo.get("dynamical_decoupling", True),
            use_readout=emo.get("readout_mitigation", True),
            help=help,
        )


class LocalJobSubmitModel(BaseModel):
    """Job submit data model for user-owned, local job/results.

    * User local Qiskit job/results, haiqu.log(job|results)
    * Data loading job
    * Execution job
    """

    experiment_id: str
    hash: Optional[str] = ""
    circuit_hash: Optional[str] = ""
    results: Optional[str] = ""
    device_id: Optional[Annotated[str, Field(max_length=200)]] = ""
    shots: Optional[str] = ""
    name: Annotated[str, Field(max_length=200)] = ""
    status: str
    job_type: str = ""
    metrics: Optional[dict] = {}


class StateCompressionParams(CompressionOptions):
    """User-facing limits for state compression (shared by StateCompression and StateCompression2D).

    Extends :class:`CompressionOptions` with the submission-only fields, so a compression job and
    compression in training enforce the same bounds on what they share.
    """

    model_config = ConfigDict(extra="ignore")

    # 2D compression leaves noise_profile unset, so None must be accepted here.
    noise_profile: Optional[str] = "default"
    max_time: float = Field(ge=0, le=MAX_COMPRESSION_TIME)
    device_id: Optional[str] = None


class StateCompressionSubmitModel(BaseModel):
    """Compression submit model."""

    experiment_id: str
    circuit_ids: Optional[list] = []  # id for circuit(s)
    compression_type: CompressionJobType = CompressionJobType.STATE_COMPRESSION
    parameters: dict

    @model_validator(mode="after")
    def _validate_parameters(self):
        # su2 equivariant compilation reuses this submit model with an unrelated set of parameters.
        if self.compression_type in (
            CompressionJobType.STATE_COMPRESSION,
            CompressionJobType.STATE_COMPRESSION_2D,
        ):
            StateCompressionParams.model_validate(self.parameters)
        return self


class StateCompressionJobModel(BaseJobModel):
    """Job returned for state compression function."""

    parameters: dict
    # Populated after job finishes
    circuit_id: Optional[str] = None
    quality: Optional[float] = None
    compression_type: CompressionJobType

    def retrieve_status(self) -> JobStatus:
        """
        Query backend for the job status.
        """
        response = cast(StateCompressionJobModel, self._retrieve_status())
        self.circuit_id = response.circuit_id

        return self.status

    def result(self) -> CircuitModel:
        """
        Return job result - compressed circuit.
        Block and wait for the job to complete.

        Job's `info` field contains additional information (not every field may be present):
            * compression_quality - quality of the compressed circuit
            * success - boolean which signals whether the compression was successful, that is input circuit was reduced
            * compression_status - status (last stage) of the compression process
            * compression_time - wall-clock time taken for the compression
            * compression_percent - percent of reduction of CNOT gates in the input circuit
            * approximation_level - approximation level which was used in the compression
        """
        super().result()

        circuit = self._client.get_circuit(circuit_id=self.circuit_id)
        return circuit

    def progress(self):
        """
        Display the progress widget, stream logs from the job.
        """
        title = "STATE COMPRESSION"
        if self.compression_type is CompressionJobType.STATE_COMPRESSION_2D:
            title = "STATE COMPRESSION 2D"
        self._progress(f"{title} JOB PROGRESS")


class Su2EquivariantCompilationJobModel(BaseJobModel):
    """Job returned for SU(2)-equivariant gate compilation.

    Mirrors the state-compression surface: ``result()`` returns the
    compressed circuit and ``fidelity`` is the achieved process fidelity of
    the compressed brick to the target unitary. The fit runs server-side;
    only the circuit and the fidelity are exposed.
    """

    parameters: dict
    # Populated after job finishes
    circuit_id: Optional[str] = None
    compression_type: CompressionJobType

    def retrieve_status(self) -> JobStatus:
        """
        Query backend for the job status.
        """
        response = cast(Su2EquivariantCompilationJobModel, self._retrieve_status())
        self.circuit_id = response.circuit_id

        return self.status

    @property
    def fidelity(self) -> Optional[float]:
        """Process fidelity of the compressed brick to the target unitary."""
        return self.quality

    def result(self) -> CircuitModel:
        """
        Return job result - the compressed circuit.
        Block and wait for the job to complete.
        """
        super().result()

        circuit = self._client.get_circuit(circuit_id=self.circuit_id)
        return circuit

    def progress(self):
        """
        Display the progress widget, stream logs from the job.
        """
        self._progress("EQUIVARIANT COMPRESSION JOB PROGRESS")


class TranspilationOptions(BaseModel):
    """Options to customize transpilation."""

    model_config = ConfigDict(extra="forbid")

    # These options are passed to qiskit.transpiler.generate_preset_pass_manager or qiskit.compiler.transpile
    optimization_level: Literal[0, 1, 2, 3] | None = None  # Qiskit default is 2, but Haiqu maps None to 3
    # Not supported: backend
    # Not supported: target
    basis_gates: list[str] | None = None
    coupling_map: list[list[int]] | None = None
    initial_layout: list[int] | None = None
    layout_method: Literal["trivial", "dense", "sabre"] | None = None
    routing_method: Literal["basic", "lookahead", "sabre", "none"] | None = None
    translation_method: Literal["translator", "synthesis"] | None = None
    scheduling_method: Literal["alap", "asap"] | None = None
    approximation_degree: float = Field(default=1.0, ge=0.0, le=1.0)
    seed_transpiler: int | None = None
    # Not supported: unitary_synthesis_method
    # Not supported: unitary_synthesis_plugin_config
    # Not supported: hls_config
    # Not supported: init_method
    # Not supported: optimization_method
    dt: float | None = None
    qubits_initially_zero: bool = True

    @field_validator("coupling_map", mode="after")
    @classmethod
    def _validate_coupling_map(cls, coupling_map):
        if coupling_map is None:
            return None

        for pair in coupling_map:
            if len(pair) != 2:
                raise ValueError("Coupling map interactions must be between qubit pairs")

            for q in pair:
                if q < 0:
                    raise ValueError("Qubit indices must be nonnegative")

        return coupling_map


class TranspilationJobModel(BaseJobModel):
    """Job model for transpilation jobs."""

    circuit_ids: list
    device_id: str
    transpilation_options: dict
    use_fractional_gates: bool = False

    # Populated after job finishes, list of circuit IDs
    transpiled_circuit_ids: Optional[list] = None

    def retrieve_status(self) -> JobStatus:
        """
        Query backend for the job status.
        """
        response = cast(TranspilationJobModel, self._retrieve_status())
        self.transpiled_circuit_ids = response.transpiled_circuit_ids

        return self.status

    def result(self) -> list[CircuitModel] | None:
        """
        Return job result - CircuitModel.
        Block and wait for the job to complete.
        """
        super().result()

        return [self._client.get_circuit(circuit_id=c_id) for c_id in self.transpiled_circuit_ids]

    def progress(self):
        """
        Display the progress widget, stream logs from the job.
        """
        self._progress("TRANSPILATION JOB PROGRESS")


class SubmitTranspilationModel(BaseModel):
    """Data model for transpilation submit request"""

    experiment_id: str
    circuit_ids: list = []
    device_id: Annotated[str, Field(max_length=200)]
    transpilation_options: TranspilationOptions = TranspilationOptions()
    seed_transpiler: int | list[int] | None = None
    use_fractional_gates: bool = False
    name: Optional[Annotated[str, Field(max_length=200)]] = ""
    description: Optional[Annotated[str, Field(max_length=1024)]] = ""


class SubmitObservableBackpropagationModel(BaseModel):
    """Data model for observable backpropagation submit request"""

    circuit_id: str
    observables: List[List[Tuple[str, float, float]]]
    max_qwc_groups: Optional[int] = Field(
        default=None, ge=1, le=100_000, description="Maximum number of QWC groups (must be >= 1)"
    )
    max_error_total: Optional[float] = Field(
        default=None, ge=0.0, description="Maximum total truncation error allowed (must be >= 0)"
    )
    max_error_per_slice: Optional[float] = Field(
        default=None, ge=0.0, description="Maximum truncation error allowed per slice (must be >= 0)"
    )


class ObservableBackpropagationModel(BaseModel):
    """Data model for observable backpropagation response"""

    optimized_circuit_ids: List[str]
    backpropagated_observables: List[List[Tuple[str, float, float]]]


class DeviceModel(BaseModel, ParseIterableMixin):
    """Haiqu supported devices"""

    id: str
    vendor: str
    name: str
    qubits: int
    status: str
    simulator: bool
    last_updated: Optional[datetime] = None
    pending_jobs: Optional[int] = None
    operation_names: Optional[List[str]] = None
    coupling_map: Optional[List[List[int]]] = None
    # Client-only: set by Haiqu.get_device(...); not part of the device catalog API.
    use_fractional_gates: bool = Field(default=False, exclude=True)


class PostprocessParams(BaseModel):
    """Parameters for postprocessing optimization.

    Only the parameters below are accepted; unknown keys are rejected so that
    arbitrary values never reach the postprocessing implementation.
    """

    model_config = ConfigDict(extra="forbid")

    method: Literal["none", "bitflip_incremental", "bitflip_steepest_descent"] = Field(
        default="bitflip_incremental", description="Post-processing method"
    )
    postprocess_iterations: int = Field(default=5, ge=1, description="Number of optimization passes (must be >= 1)")
    use_fast_eval: bool = Field(default=True, description="Enable fast evaluation")
    seed: Optional[int] = Field(default=None, ge=0, description="Random seed (must be >= 0 if provided)")


class PostprocessRequest(BaseModel):
    """Request model for postprocessing endpoint."""

    lp_problem: Optional[str] = Field(
        default=None,
        min_length=1,
        description="Deprecated QUBO serialized as LP file content",
    )
    polynomial_problem: Optional[dict] = Field(
        default=None,
        description="OptimizationProblem serialized as polynomial JSON",
    )
    counts: dict[str, Union[int, float]] = Field(description="Mapping of bitstring -> measurement count/probability")
    params: Optional[PostprocessParams] = None

    @field_validator("counts")
    @classmethod
    def _validate_counts(cls, counts: dict[str, Union[int, float]]) -> dict[str, Union[int, float]]:
        """Reject malformed bitstring keys and negative counts."""
        for bitstring, value in counts.items():
            if not bitstring or any(char not in "01" for char in bitstring):
                raise ValueError("Count keys must be non-empty bitstrings containing only '0' and '1'.")
            if value < 0:
                raise ValueError("Count values must be non-negative.")
        return counts

    @model_validator(mode="after")
    def _validate_problem_wire(self):
        if (self.lp_problem is None) == (self.polynomial_problem is None):
            raise ValueError("Provide exactly one of lp_problem or polynomial_problem.")
        return self


class PostprocessResponse(BaseModel):
    """Response model for postprocessing endpoint."""

    optimized_costs: dict[str, float]
    optimized_counts: dict[str, Union[int, float]]


class PostprocessSKQDParams(BaseModel):
    """Parameters for SKQD postprocessing (SQD diagonalization).

    Only the parameters below are accepted; unknown keys are rejected so that
    arbitrary values never reach the SQD implementation.
    """

    model_config = ConfigDict(extra="forbid")

    samples_per_batch: int = Field(default=100, ge=1, description="Samples per SQD batch")
    num_batches: int = Field(default=5, ge=1, description="Number of subsampling batches")
    max_iterations: int = Field(default=15, ge=1, description="Max SQD self-consistent iterations")
    symmetrize_spin: bool = Field(default=True, description="Enforce spin symmetry in SQD")
    configuration_recovery: bool = Field(default=False, description="Apply configuration recovery to refine noisy bitstrings")
    seed: Optional[int] = Field(default=None, ge=0, description="Random seed")


class PostprocessSKQDRequest(BaseModel):
    """Request model for SKQD postprocessing endpoint."""

    h1e: list[list[float]]
    h2e: list[list[list[list[float]]]]
    results: list[dict[str, float]]
    num_shots: int = Field(ge=1, description="Number of measurement shots (must be >= 1)")
    norb: int = Field(ge=1, le=MAX_ORBITALS, description="Number of spatial orbitals (must be >= 1)")
    nelec: Tuple[Annotated[int, Field(ge=0)], Annotated[int, Field(ge=0)]]
    params: Optional[PostprocessSKQDParams] = None

    def model_post_init(self, __context):
        """Each spin channel cannot hold more electrons than there are orbitals."""
        super().model_post_init(__context)
        if self.nelec[0] > self.norb or self.nelec[1] > self.norb:
            raise ValueError("Each entry of nelec must not exceed norb.")


class PostprocessSKQDResponse(BaseModel):
    """Response model for SKQD postprocessing endpoint."""

    energy: float
    subspace_dimension: int
    iteration_history: list[dict] = Field(
        default=[],
        description=(
            "Per-iteration results. Each dict has: "
            "'energy' (float, best energy across batches), "
            "'subspace_dimension' (int, subspace dim of best batch), "
            "'runtime' (float, seconds for the full iteration)."
        ),
    )


class SKQDResult:
    """Result of an SKQD postprocess call.

    Attributes:
        energy: Best ground-state energy estimate across all iterations.
        subspace_dimension: Dimension of the CI subspace for the best energy.
        amplitudes: CI coefficients (1-D array). The ground state is
            reconstructed as
            |psi> = sum_i amplitudes[i] |ci_strs_a[i]> |ci_strs_b[i]>.
        ci_strs_a: Alpha-spin determinant strings (1-D integer array).
            Each integer encodes which orbitals are occupied by alpha
            electrons. To read orbital j, check ``(integer >> j) & 1``.
        ci_strs_b: Beta-spin determinant strings (1-D integer array).
            Same encoding as ci_strs_a but for beta electrons.
        orbital_occupancies_alpha: Expected alpha occupation per orbital
            (1-D array of length norb).
        orbital_occupancies_beta: Expected beta occupation per orbital
            (1-D array of length norb).
        iteration_history: List of per-iteration dicts, each with keys
            'energy' (float), 'subspace_dimension' (int), 'runtime' (float).

    Example:
        For norb=3 the determinant integer encodes occupations as::

            integer  binary   occupied orbitals
            -------  ------   -----------------
            5        101      orbitals 0 and 2
            3        011      orbitals 0 and 1
            6        110      orbitals 1 and 2

        A 3-orbital Hubbard model with nelec=(2, 2) might return::

            result = SKQDResult(
                energy=-4.862,
                subspace_dimension=9,
                amplitudes=[0.872, -0.345, -0.345, 0.012, ...],
                ci_strs_a=[3, 5, 6, 3, ...],  # 3 -> orbs 0,1 | 5 -> orbs 0,2 | 6 -> orbs 1,2
                ci_strs_b=[3, 5, 6, 5, ...],
                orbital_occupancies_alpha=[0.78, 0.66, 0.56],
                orbital_occupancies_beta=[0.78, 0.66, 0.56],
                iteration_history=[
                    {"energy": -4.750, "subspace_dimension": 9, "runtime": 0.02},
                    {"energy": -4.862, "subspace_dimension": 9, "runtime": 0.01},
                ],
            )

        To convert a determinant integer to a list of occupied orbitals::

            det = 5  # norb=3
            occupied = [j for j in range(norb) if (det >> j) & 1]
            # occupied == [0, 2]
    """

    def __init__(
        self,
        energy: float,
        subspace_dimension: int,
        iteration_history: Optional[list[dict]] = None,
        amplitudes: Optional[list] = None,
        ci_strs_a: Optional[list] = None,
        ci_strs_b: Optional[list] = None,
        orbital_occupancies_alpha: Optional[list] = None,
        orbital_occupancies_beta: Optional[list] = None,
    ):
        self.energy = energy
        self.subspace_dimension = subspace_dimension
        self.iteration_history = iteration_history or []
        self.amplitudes = np.asarray(amplitudes).ravel() if amplitudes is not None else None
        self.ci_strs_a = np.asarray(ci_strs_a, dtype=np.int64).ravel() if ci_strs_a is not None else None
        self.ci_strs_b = np.asarray(ci_strs_b, dtype=np.int64).ravel() if ci_strs_b is not None else None
        self.orbital_occupancies_alpha = np.array(orbital_occupancies_alpha) if orbital_occupancies_alpha is not None else None
        self.orbital_occupancies_beta = np.array(orbital_occupancies_beta) if orbital_occupancies_beta is not None else None

    def best_energy_per_iteration(self) -> list[float]:
        """Return the best (minimum) energy from each iteration.

        Useful for plotting convergence across SQD iterations.
        """
        return [it["energy"] for it in self.iteration_history]

    def best_subspace_dimension_per_iteration(self) -> list[int]:
        """Return the subspace dimension corresponding to the best energy per iteration."""
        return [it["subspace_dimension"] for it in self.iteration_history]

    def runtimes_per_iteration(self) -> list[float]:
        """Return the runtime in seconds for each iteration."""
        return [it["runtime"] for it in self.iteration_history]

    def save_to_json(self, path: str) -> None:
        """Save result to a JSON file."""
        data = {
            "energy": self.energy,
            "subspace_dimension": self.subspace_dimension,
            "iteration_history": self.iteration_history,
        }
        if self.amplitudes is not None:
            data["amplitudes"] = self.amplitudes.tolist()
        if self.ci_strs_a is not None:
            data["ci_strs_a"] = self.ci_strs_a.tolist()
        if self.ci_strs_b is not None:
            data["ci_strs_b"] = self.ci_strs_b.tolist()
        if self.orbital_occupancies_alpha is not None:
            data["orbital_occupancies_alpha"] = self.orbital_occupancies_alpha.tolist()
        if self.orbital_occupancies_beta is not None:
            data["orbital_occupancies_beta"] = self.orbital_occupancies_beta.tolist()
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load_from_json(cls, path: str) -> "SKQDResult":
        """Load result from a JSON file."""
        with open(path) as f:
            data = json.load(f)
        return cls(
            energy=data["energy"],
            subspace_dimension=data["subspace_dimension"],
            iteration_history=data.get("iteration_history", []),
            amplitudes=data.get("amplitudes"),
            ci_strs_a=data.get("ci_strs_a"),
            ci_strs_b=data.get("ci_strs_b"),
            orbital_occupancies_alpha=data.get("orbital_occupancies_alpha"),
            orbital_occupancies_beta=data.get("orbital_occupancies_beta"),
        )

    def __repr__(self):
        parts = [
            f"  energy={self.energy}",
            f"  subspace_dimension={self.subspace_dimension}",
            f"  num_iterations={len(self.iteration_history)}",
        ]
        if self.amplitudes is not None:
            parts.append(f"  num_determinants={len(self.amplitudes)}")
        if self.orbital_occupancies_alpha is not None:
            parts.append(
                f"  orbital_occupancies_alpha={np.array2string(self.orbital_occupancies_alpha, precision=4, separator=', ')}"
            )
        if self.orbital_occupancies_beta is not None:
            parts.append(
                f"  orbital_occupancies_beta={np.array2string(self.orbital_occupancies_beta, precision=4, separator=', ')}"
            )
        history = self.iteration_history
        if history:
            if len(history) <= 4:
                lines = [f"    {it}" for it in history]
            else:
                lines = [f"    {it}" for it in history[:2]]
                lines.append(f"    ... ({len(history) - 4} more iterations)")
                lines.extend(f"    {it}" for it in history[-2:])
            parts.append("  iteration_history=[\n" + ",\n".join(lines) + "\n  ]")
        return "SKQDResult(\n" + ",\n".join(parts) + "\n)"


class SKQDSubmitModel(BaseModel):
    """Data model for SKQD postprocessing job submission."""

    experiment_id: str
    name: Annotated[str, Field(max_length=200)] = "SKQD Postprocessing"
    h1e: list[list[float]]
    h2e: list[list[list[list[float]]]]
    results: list[dict[str, float]]
    num_shots: int = Field(ge=1, description="Number of measurement shots (must be >= 1)")
    norb: int = Field(ge=1, le=MAX_ORBITALS, description="Number of spatial orbitals (must be >= 1)")
    nelec: Tuple[Annotated[int, Field(ge=0)], Annotated[int, Field(ge=0)]]
    params: Optional[PostprocessSKQDParams] = None

    def model_post_init(self, __context):
        """Each spin channel cannot hold more electrons than there are orbitals."""
        super().model_post_init(__context)
        if self.nelec[0] > self.norb or self.nelec[1] > self.norb:
            raise ValueError("Each entry of nelec must not exceed norb.")


class SKQDJobModel(BaseJobModel):
    """Job model for SKQD postprocessing jobs.

    Output data (energy, subspace_dimension, iteration_history) is stored
    in the inherited ``info`` dict so that adding or removing output fields
    does not require a database migration.
    """

    # Input data (stored in DB for the worker to pick up)
    h1e: Optional[list[list[float]]] = None
    h2e: Optional[list[list[list[list[float]]]]] = None
    results: Optional[list[dict[str, float]]] = None
    num_shots: Optional[int] = None
    norb: Optional[int] = None
    nelec: Optional[Tuple[int, int]] = None
    params: Optional[dict] = None

    # Output data lives in self.info (populated by worker when done)

    def retrieve_status(self) -> JobStatus:
        """Query backend for the job status."""
        self._retrieve_status()
        return self.status

    def result(self) -> Union[SKQDResult, None]:
        """Return the SKQD postprocessing result.

        Blocks until the job completes.

        Returns:
            SKQDResult: Object with energy, CI state, orbital occupancies, and
                iteration history. See :class:`SKQDResult` for field details.

        Raises:
            Exception: If the job failed or was cancelled.

        Job's ``info`` field contains the output data:
            * energy - best ground-state energy estimate
            * subspace_dimension - CI subspace dimension for the best energy
            * amplitudes - CI coefficients of the ground state
            * ci_strs_a / ci_strs_b - alpha/beta determinant strings
            * orbital_occupancies_alpha / orbital_occupancies_beta - per-orbital occupancies
            * iteration_history - per-iteration dicts with energy, subspace_dimension, runtime
        """
        super().result()

        info = self.info or {}
        return SKQDResult(
            energy=info.get("energy"),
            subspace_dimension=info.get("subspace_dimension"),
            iteration_history=info.get("iteration_history", []),
            amplitudes=info.get("amplitudes"),
            ci_strs_a=info.get("ci_strs_a"),
            ci_strs_b=info.get("ci_strs_b"),
            orbital_occupancies_alpha=info.get("orbital_occupancies_alpha"),
            orbital_occupancies_beta=info.get("orbital_occupancies_beta"),
        )

    def progress(self):
        """Display the progress widget, stream logs from the job."""
        self._progress("SKQD POSTPROCESSING JOB PROGRESS")


class LRQAOACircuitSubmitModel(BaseModel):
    """Submit model for LR-QAOA circuit generation."""

    experiment_id: str
    lp_problem: Optional[str] = Field(
        default=None,
        min_length=1,
        description="Deprecated QUBO serialized as LP file content",
    )
    polynomial_problem: Optional[dict] = Field(
        default=None,
        description="OptimizationProblem serialized as polynomial JSON",
    )
    p: int = Field(ge=1, description="Number of QAOA layers (must be >= 1)")
    initial_state_qpy: Optional[str] = None  # QPY dump of initial state circuit
    alphas: Optional[list[float]] = Field(default=None, description="Cost operator parameters (length must match p)")
    betas: Optional[list[float]] = Field(default=None, description="Mixer operator parameters (length must match p)")
    delta: float = Field(default=0.5, description="Ramp parameter (typical values are between 0 and 1)")
    name: Annotated[str, Field(max_length=200)]

    def model_post_init(self, __context):
        """Validate alphas and betas lengths match p, and warn if delta is unusual."""
        super().model_post_init(__context)
        if (self.lp_problem is None) == (self.polynomial_problem is None):
            raise ValueError("Provide exactly one of lp_problem or polynomial_problem.")
        if self.alphas is not None and len(self.alphas) != self.p:
            raise ValueError(f"alphas length ({len(self.alphas)}) must match p ({self.p})")
        if self.betas is not None and len(self.betas) != self.p:
            raise ValueError(f"betas length ({len(self.betas)}) must match p ({self.p})")


# Characters allowed in an observable term string: the Paulis plus the single-qubit
# computational-basis projectors |0><0| ("0") and |1><1| ("1").
_ALLOWED_OBSERVABLE_TERM_CHARS = frozenset("IXYZ01")


def validate_observables_map(
    observables: Dict[str, Tuple[List[str], List[float]]],
) -> Dict[str, Tuple[List[str], List[float]]]:
    """Reject observable maps no worker can evaluate, before a job is persisted.

    Shared by the variational and pretraining submit models, so an unusable map raises where the
    user called the SDK rather than surfacing as a failed job. Checks that the map is non-empty,
    that every observable has at least one term with exactly one coefficient per term, and that
    term strings are same-length and over the alphabet ``{I, X, Y, Z, 0, 1}``.
    """
    if not observables:
        raise ValueError("observables must not be empty: map each free symbol of the loss expression to its observable.")

    for name, (terms, coefficients) in observables.items():
        if not terms:
            raise ValueError(f"observable {name!r} must have at least one term.")
        if len(terms) != len(coefficients):
            raise ValueError(
                f"observable {name!r} has {len(terms)} term(s) but {len(coefficients)} coefficient(s); "
                "each term needs exactly one coefficient."
            )
        for term in terms:
            if not term:
                raise ValueError(f"observable {name!r} must not contain an empty term string.")
            if len(term) > MAX_OBSERVABLE_QUBITS:
                raise ValueError(
                    f"observable {name!r} term of length {len(term)} exceeds the {MAX_OBSERVABLE_QUBITS}-qubit maximum."
                )
            invalid = sorted(set(term) - _ALLOWED_OBSERVABLE_TERM_CHARS)
            if invalid:
                raise ValueError(
                    f"observable {name!r} term {term!r} contains invalid characters {invalid}; allowed: I, X, Y, Z, 0, 1."
                )

    # Every term acts on the same register, so a length mismatch means a malformed term string.
    widths = {len(term) for terms, _ in observables.values() for term in terms}
    if len(widths) > 1:
        raise ValueError(
            f"observable term strings must all have the same length (one character per qubit); found {sorted(widths)}."
        )

    return observables


class VariationalProblemSubmitModel(BaseModel):
    """Submit model for variational problem execution."""

    experiment_id: str
    circuit_id: str  # The logged ansatz circuit ID
    loss_expression: str = Field(
        min_length=1,
        max_length=MAX_MATH_EXPRESSION_LENGTH,
        description='Loss expression in terms of observables, e.g. "x / y"',
    )
    observables: Dict[str, Tuple[List[str], List[float]]]  # {symbol_name: ([term_strings], [coefficients])}
    shots: int = Field(default=1000, ge=1, description="Number of measurement shots (must be >= 1)")
    device_id: Annotated[str, Field(max_length=200)]
    options: Optional[dict] = None
    initial_parameters: Optional[List[float]] = None
    optimizer_options: OptimizerOptionsUnion = Field(default_factory=NFTOptimizerOptions)
    use_mitigation: bool = False
    use_compression: bool = False
    compression_options: Optional[CompressionOptions] = None
    name: Optional[Annotated[str, Field(max_length=200)]] = ""
    description: Optional[Annotated[str, Field(max_length=1024)]] = ""

    @field_validator("observables")
    @classmethod
    def _check_observables(cls, observables):
        return validate_observables_map(observables)


class VariationalCompressionStats:
    """Per-step compression statistics from a variational optimization run."""

    def __init__(
        self,
        per_step_quality: List[float],
        per_step_percent: Optional[List[float]] = None,
        **_ignored,
    ):
        self.per_step_quality = per_step_quality
        self.per_step_percent = per_step_percent or []
        self.mean_quality = float(sum(per_step_quality) / len(per_step_quality)) if per_step_quality else 0.0
        self.mean_compression_percent = (
            float(sum(self.per_step_percent) / len(self.per_step_percent)) if self.per_step_percent else 0.0
        )

    def __repr__(self):
        return (
            f"VariationalCompressionStats("
            f"mean_quality={self.mean_quality:.4f}, "
            f"mean_compression_percent={self.mean_compression_percent:.1f}%, "
            f"steps={len(self.per_step_quality)})"
        )


def _format_vector(values: List[float], *, max_vals: int = 5) -> str:
    """Render a numeric vector for a repr, truncating long ones to their first few entries."""
    if len(values) > max_vals:
        preview = ", ".join(f"{v:.6g}" for v in values[:max_vals])
        return f"[{preview}, ...] ({len(values)} values)"
    return repr(values)


class VariationalResult:
    """Result of a variational optimization job.

    Attributes:
        optimal_parameters: The optimized parameter values.
        min_loss: The minimum loss value found.
        loss_history: Loss values recorded during optimization. Cadence depends
            on the optimizer: NFT records one entry per optimizer iteration
            (parameter update); scipy methods record one entry per objective /
            circuit evaluation (so length can exceed ``maxiter`` and is capped
            by ``maxfev``).
        weights_history: Weight vectors parallel to ``loss_history`` —
            ``weights_history[i]`` is the weight vector associated with
            ``loss_history[i]``.
        compression_stats: Optional per-step compression statistics when
            compression-in-training was enabled.
    """

    def __init__(
        self,
        *,
        optimal_parameters: List[float],
        min_loss: float,
        loss_history: List[float],
        weights_history: Optional[List[List[float]]] = None,
        compression_stats: Optional[VariationalCompressionStats] = None,
    ):
        self.optimal_parameters = optimal_parameters
        self.min_loss = min_loss
        self.loss_history = loss_history
        self.weights_history = weights_history
        self.compression_stats = compression_stats

    @staticmethod
    def _format_history(values: List[float], *, max_entries: int = 5) -> str:
        if len(values) > max_entries:
            preview = [f"{v:.6f}" for v in values[:max_entries]]
            return f"[{', '.join(preview)}, ...] ({len(values)} entries)"
        return f"[{', '.join(f'{v:.6f}' for v in values)}]"

    @classmethod
    def _format_weights_history(cls, weights_history: Optional[List[List[float]]], *, max_entries: int = 5) -> str:
        if weights_history is None:
            return "None"
        if len(weights_history) > max_entries:
            return f"[...] ({len(weights_history)} entries)"
        return "[" + ", ".join(_format_vector(w) for w in weights_history) + "]"

    def __repr__(self):
        return (
            f"VariationalResult(\n"
            f"  min_loss={self.min_loss},\n"
            f"  optimal_parameters={_format_vector(self.optimal_parameters)},\n"
            f"  loss_history={self._format_history(self.loss_history)},\n"
            f"  weights_history={self._format_weights_history(self.weights_history)}\n"
            f")"
        )


class FunctionTomographyResult:
    """The outcome of a function-tomography fit.

    Attributes:
        coefficients: Fitted coefficients, shape ``(m_1, ..., m_dim)``. These are the
            coefficients of ``f(x) = sum_j c_j g_j(x)`` in the basis named by
            ``basis_functions``, normalized so that the integral of ``f**2`` over ``interval``
            is 1, or, for a fit on a custom grid, so that the sum of ``f**2`` over the grid
            points is 1. Nothing else is needed to evaluate ``f``. Axis 0 takes the leading
            (most significant) qubits of each bitstring. :meth:`build_function` returns
            ``f`` as a callable, and :meth:`build_expression` as a SymPy expression.
        basis_functions: The basis family, or the expressions, used on each axis. Expressions
            in the result of a completed job have been validated, but expressions from any other
            source, such as the ``info`` of a failed job, are parsed by SymPy as Python code, so
            only use ones you trust.
        interval: ``(lo, hi)`` per axis, or ``None`` for a fit on a custom grid.
        num_qubits: Register qubits per axis.
        loss: Final value of the fit's objective. Smaller is a closer fit to the
            measured distributions.
        converged: Whether the optimizer reported convergence.
        basis_condition: Condition number of the basis on the register's grid. Large
            values mean the coefficients are poorly determined there, typically because
            the chosen basis functions are nearly linearly dependent; ``None`` if it could not
            be computed.
    """

    def __init__(self, *, coefficients, basis_functions, interval, num_qubits, loss, converged, basis_condition):
        self.coefficients = np.asarray(coefficients, dtype=float)
        self.basis_functions = basis_functions
        self.interval = None if interval is None else [tuple(entry) for entry in interval]
        self.num_qubits = list(num_qubits)
        self.loss = loss
        self.converged = converged
        self.basis_condition = basis_condition

    def build_function(self, *, scale: Optional[str] = None, absolute: bool = False) -> Callable[..., np.ndarray]:
        """Return the fitted function ``f`` as a callable, evaluable anywhere on the interval or grid.

        The callable takes one coordinate per axis, in axis order: ``f(x)`` for one axis,
        ``f(x, y)`` for two, and so on. It evaluates ``f = sum_j c_j g_j`` there. Coordinates may
        be scalars or arrays of any shape that broadcast together, such as the output of
        ``numpy.meshgrid``; the result has their broadcast shape. Coordinates are used as given,
        without mapping the interval onto the basis family's own domain.

        Args:
            scale: Normalization of the returned values. Defaults to ``"interval"``, or to ``"grid"``
                for a fit on a custom grid.

                * ``"interval"``: the scale of :attr:`coefficients`, with the integral of ``f**2`` over
                  the interval equal to 1. It does not depend on the number of qubits, so fits on
                  registers of different sizes can be compared directly. Not available for a fit on a
                  custom grid, which has no interval.
                * ``"grid"``: the amplitude scale of the register. Evaluated at the register's grid
                  points, the values form a unit-norm state vector. The grid points of an axis with
                  ``n`` qubits on ``(lo, hi)`` are the cell centres ``lo + (i + 1/2) * (hi - lo) / 2**n``
                  for ``i = 0, ..., 2**n - 1``, not ``numpy.linspace(lo, hi, 2**n)``. On a custom grid
                  they are the points that were submitted, and this is the scale of
                  :attr:`coefficients`.

                Neither scale restores the magnitude of the loaded function: the measured state is
                normalized, so only the shape of ``f`` is recovered.
            absolute: Return ``|f|``. Use it when the fit was given only the unrotated basis: those
                measurements determine ``|f|`` but not its sign.

        Returns:
            Callable ``f(*coords) -> numpy.ndarray``.

        Raises:
            ValueError: If ``scale`` is unknown, if it is ``"interval"`` for a fit on a custom grid,
                or if this result's per-axis fields disagree on the number of axes. The returned
                callable raises ``ValueError`` if it is given the wrong number of coordinates, or
                coordinates that do not broadcast together.

        Examples:
            >>> f = result.build_function()
            >>> f(np.linspace(-1, 1, 200))  # one axis
            >>> f2 = result_2d.build_function()
            >>> xs, ys = np.meshgrid(np.linspace(-1, 1, 50), np.linspace(-1, 1, 50))
            >>> f2(xs, ys)  # two axes, evaluated on a 50 x 50 grid
        """
        coefficients = self._scaled_coefficients(scale)
        num_axes = coefficients.ndim
        # Built once here, so custom expressions are parsed once rather than on every call.
        bases = [axis_basis(entry, m) for entry, m in zip(self.basis_functions, coefficients.shape)]

        def evaluate(*coords) -> np.ndarray:
            if len(coords) != num_axes:
                raise ValueError(f"expected {num_axes} coordinate(s), one per axis, but got {len(coords)}")
            arrays = np.broadcast_arrays(*(np.asarray(coord, dtype=float) for coord in coords))
            shape = arrays[0].shape
            values = contract(coefficients, [basis(array.ravel()) for basis, array in zip(bases, arrays)]).reshape(shape)
            return np.abs(values) if absolute else values

        return evaluate

    def build_expression(self, *, scale: Optional[str] = None, absolute: bool = False) -> sympy.Expr:
        """Return the fitted function ``f`` as a SymPy expression.

        The expression is ``f = sum_j c_j g_j`` written out in full. It depends on ``x`` for a fit
        with one axis, and on ``x_0, x_1, ...``, one variable per axis in axis order, for a fit with
        several. The polynomial families are written out as explicit polynomials, and the Fourier
        family as ``1, cos(pi*x), sin(pi*x), cos(2*pi*x), ...``.

        A one-axis expression can be passed as is to :meth:`~haiqu.sdk.quantum_haiqu.Haiqu.function_loading`,
        which samples it at the midpoints of the same bins the fit used. To prepare the state the fit
        describes, load it on the fit's ``num_qubits`` and ``interval``. Function loading normalizes
        the state it prepares, so ``scale`` makes no difference there.

        The expression of a fit on a custom grid is valid at any point, but function loading would
        sample it on a uniform grid. To prepare the state of such a fit, evaluate :meth:`build_function`
        at the grid points instead and pass the values to
        :meth:`~haiqu.sdk.quantum_haiqu.Haiqu.vector_loading`.

        Args:
            scale: Normalization of the expression, as in :meth:`build_function`.
            absolute: Return ``|f|``, as ``Abs(...)``. Use it when the fit was given only the
                unrotated basis: those measurements determine ``|f|`` but not its sign.

        Returns:
            sympy.Expr: The fitted function.

        Raises:
            ValueError: As :meth:`build_function`.

        Examples:
            Load the state a one-axis fit describes:

            >>> (low, high), = result.interval
            >>> job = haiqu.function_loading(num_qubits=result.num_qubits[0],
            ...                              func=result.build_expression(absolute=True),
            ...                              interval_start=low, interval_end=high)

            A two-axis fit on a custom ``grid`` is loaded from its values at the grid points instead:

            >>> amplitudes = result.build_function()(grid[..., 0], grid[..., 1]).ravel()
            >>> job = haiqu.vector_loading(amplitudes)
        """
        coefficients = self._scaled_coefficients(scale)
        if coefficients.ndim == 1:
            symbols = [sympy.Symbol("x")]
        else:
            symbols = [sympy.Symbol(f"x_{axis}") for axis in range(coefficients.ndim)]
        bases = [
            axis_basis_expressions(entry, m, symbol)
            for entry, m, symbol in zip(self.basis_functions, coefficients.shape, symbols)
        ]
        expression = contract_expressions(coefficients, bases)
        return sympy.Abs(expression) if absolute else expression

    def _scaled_coefficients(self, scale: Optional[str]) -> np.ndarray:
        """Return :attr:`coefficients` on the given scale, after checking the result is consistent."""
        num_axes = self.coefficients.ndim
        interval = self.interval if self.interval is not None else [None] * num_axes
        if not len(self.basis_functions) == len(interval) == len(self.num_qubits) == num_axes:
            raise ValueError(
                f"The tomography result is inconsistent: coefficients have {num_axes} axes, but basis_functions, "
                f"interval and num_qubits have {len(self.basis_functions)}, {len(interval)} and "
                f"{len(self.num_qubits)} entries. Please contact support."
            )
        scales = ("grid", "interval")
        if scale is None:
            scale = "grid" if self.interval is None else "interval"
        if scale not in scales:
            raise ValueError(f"unknown scale {scale!r}; expected one of {list(scales)}")
        if scale == "interval" and self.interval is None:
            raise ValueError("this fit ran on a custom grid, which has no interval to normalize over; use scale='grid'")
        # Coefficients are stored on the interval scale, or on the grid scale for a custom grid.
        factor = 1.0
        if scale == "grid" and self.interval is not None:
            factor = math.sqrt(
                math.prod((high - low) / 2**qubits for (low, high), qubits in zip(self.interval, self.num_qubits))
            )
        return self.coefficients * factor

    def __repr__(self):
        return (
            f"FunctionTomographyResult(coefficients={_format_vector(self.coefficients.ravel())}, "
            f"shape={self.coefficients.shape}, basis_functions={self.basis_functions}, "
            f"loss={self.loss}, converged={self.converged}, basis_condition={self.basis_condition})"
        )


_TOMOGRAPHY_SUBMISSION_MODELS = {TomographyType.VARIATIONAL_FUNCTION: VariationalFunctionSubmission}


class TomographySubmitModel(BaseModel):
    """Tomography submit payload data model."""

    experiment_id: str
    name: Annotated[str, Field(max_length=200)] = ""
    description: Optional[Annotated[str, Field(max_length=1024)]] = ""
    tomography_type: TomographyType = TomographyType.VARIATIONAL_FUNCTION
    parameters: dict
    data: dict

    @model_validator(mode="after")
    def _validate_payload(self):
        model = _TOMOGRAPHY_SUBMISSION_MODELS.get(self.tomography_type)
        if model is not None:
            submission = model.model_validate({"parameters": self.parameters, "data": self.data})
            # Store the validated payload, so everything downstream reads the settings with the
            # omitted defaults filled in and the measurements coerced to plain floats.
            self.parameters = submission.parameters.model_dump()
            self.data = submission.data.model_dump()
        return self


class TomographyJobModel(BaseJobModel):
    """Tomography Job (running on Haiqu backend).

    The submitted measurements are deliberately absent: they dwarf the rest of the job and
    nothing reading a job back needs them.
    """

    parameters: dict
    tomography_type: TomographyType = TomographyType.VARIATIONAL_FUNCTION

    def retrieve_status(self) -> JobStatus:
        """Query backend for the job status."""
        self._retrieve_status()
        return self.status

    def result(self) -> Union["FunctionTomographyResult", None]:
        """Return the tomography result.

        Blocks until the job completes.

        Returns:
            FunctionTomographyResult | None: the fitted coefficients and fit diagnostics, or
                ``None`` if no result is available, as when waiting is interrupted. See
                :class:`FunctionTomographyResult` for field details.

        Raises:
            Exception: If the job failed or was cancelled.
        """
        super().result()

        info = self.info or {}
        if self.status != JobStatus.DONE or info.get("coefficients") is None:
            return None

        return FunctionTomographyResult(
            coefficients=info["coefficients"],
            basis_functions=info.get("basis_functions"),
            interval=info.get("interval"),
            num_qubits=info.get("num_qubits", []),
            loss=info.get("loss"),
            converged=info.get("converged"),
            basis_condition=info.get("basis_condition"),
        )

    def progress(self):
        """Display the progress widget, stream logs from the job."""
        self._progress("TOMOGRAPHY JOB PROGRESS")


class VariationalJobModel(BaseJobModel):
    """Job returned for variational problem execution."""

    circuit_id: str
    loss_expression: str  # sympy objective as a string; "x" for a linear single-observable problem
    observables: Dict[str, Tuple[List[str], List[float]]]  # {symbol_name: ([term_strings], [coefficients])}
    shots: int
    device_id: str
    options: Optional[dict] = None
    optimizer_options: Optional[dict] = None
    use_mitigation: bool = False

    # Populated after job finishes
    optimal_parameters: Optional[List[float]] = None
    min_loss: Optional[float] = None
    loss_history: Optional[List[float]] = None
    weights_history: Optional[List[List[float]]] = None
    compression_stats: Optional[dict] = None

    def retrieve_status(self) -> JobStatus:
        """Query backend for the job status."""
        response = cast(VariationalJobModel, self._retrieve_status())
        self.optimal_parameters = response.optimal_parameters
        self.min_loss = response.min_loss
        self.loss_history = response.loss_history
        self.weights_history = response.weights_history
        self.compression_stats = response.compression_stats
        return self.status

    def result(self) -> Union[VariationalResult, None]:
        """Return the optimization result.

        Blocks until the job completes.

        Returns:
            VariationalResult | None: The optimization result, or ``None`` if not
            available (e.g. from a dry run job). See ``VariationalResult`` for
            attribute details.

        Raises:
            Exception: If the job failed or was cancelled.

        Job's ``info`` field contains additional information (not every field may be present):

            * loss_history - history of losses during the optimization (NFT: per
              iteration; scipy: per circuit evaluation)
            * weights_history - weight vectors parallel to loss_history
        """
        super().result()

        if self.optimal_parameters is None or self.min_loss is None or self.loss_history is None:
            return None

        comp_stats = None
        if self.compression_stats:
            comp_stats = VariationalCompressionStats(**self.compression_stats)

        return VariationalResult(
            optimal_parameters=self.optimal_parameters,
            min_loss=self.min_loss,
            loss_history=self.loss_history,
            weights_history=self.weights_history,
            compression_stats=comp_stats,
        )

    @property
    def qpu_cost(self) -> Optional[dict]:
        """
        Actual QPU cost after execution. Pricing varies by vendor
        (e.g. time-based for IBM, shot-based for AWS).
        Returns None if there is no QPU cost (e.g. simulator execution).

        Returns:
            dict or None: ``{"native": {"amount": <float>, "unit": "<vendor_unit>"},
            "converted": {"amount": <dollars>, "unit": "USD"}}``

        Warning:
            This property blocks the current CPU thread until the job reaches a
            terminal state (Done/Error), similarly to ``result()``. Use ``retrieve_status()``
            to first check the state of the job to omit the prolonged thread blockade.
        """
        self.result()

        if self.info is None:
            return None
        return self.info.get("qpu_cost")

    @property
    def session_cost(self) -> Optional[dict]:
        """
        Total session cost after execution, based on IBM Quantum Runtime Session
        wall-clock time. See `IBM Session documentation
        <https://docs.quantum.ibm.com/run/sessions>`_ for details.
        Returns None if there is no session cost (e.g. simulator execution).

        Returns:
            dict or None: ``{"native": {"amount": <seconds>, "unit": "s"},
            "converted": {"amount": <dollars>, "unit": "USD"}}``

        Warning:
            This property blocks the current CPU thread until the job reaches a
            terminal state (Done/Error), similarly to ``result()``. Use ``retrieve_status()``
            to first check the state of the job to omit the prolonged thread blockade.
        """
        self.result()

        if self.info is None:
            return None
        return self.info.get("session_cost")

    @property
    def estimated_qpu_cost(self) -> Optional[dict]:
        """
        Estimated QPU cost for the variational optimization, computed from the
        ansatz circuit, shots, optimizer's maximum iteration count, and the device
        cost model. Populated when the job was submitted with ``dry_run=True``;
        otherwise ``None``.

        Returns:
            dict or None: ``{"native": {"amount": <seconds|shots>, "unit": "<vendor_unit>"},
            "converted": {"amount": <dollars>, "unit": "USD"},
            "warning": <str | None>}``. When the job was submitted with
            ``use_session=True``, ``warning`` is populated with the string
            ``"Session mode also bills classical optimization and parameter-update
            time, not included here."``

        Warning:
            This property blocks the current CPU thread until the job reaches a
            terminal state (Done/Error), similarly to ``result()``. Use ``retrieve_status()``
            to first check the state of the job to omit the prolonged thread blockade.
        """
        self.result()

        if self.info is None:
            return None
        return self.info.get("estimated_qpu_cost")

    def progress(self):
        """Display the progress widget, stream logs from the job."""
        self._progress("VARIATIONAL JOB PROGRESS")


class PretrainingJobType(enum.Enum):
    """Class for `pretrain_type`."""

    PRETRAIN = "Pretrain"
    MPS_GRADIENT = "MpsGradient"


class PretrainingSubmitModel(BaseModel):
    """Submit model for pretraining variational circuits."""

    experiment_id: str
    circuit_id: str  # The logged ansatz circuit ID
    loss_expression: str = Field(
        min_length=1,
        max_length=MAX_MATH_EXPRESSION_LENGTH,
        description='sympy objective as a string; "x" for a linear single-observable problem',
    )
    observables: Dict[str, Tuple[List[str], List[float]]]  # {symbol_name: ([term_strings], [coefficients])}
    name: Optional[Annotated[str, Field(max_length=200)]] = ""
    description: Optional[Annotated[str, Field(max_length=1024)]] = ""
    max_time: Optional[float] = None
    seed: Optional[int] = None
    initial_parameters: Optional[List[float]] = None
    options: Optional[dict] = None
    pretrain_type: str = PretrainingJobType.PRETRAIN.value

    @field_validator("observables")
    @classmethod
    def _check_observables(cls, observables):
        return validate_observables_map(observables)


class PretrainingJobModel(BaseJobModel):
    """Job model for pretraining variational circuits."""

    circuit_id: str
    loss_expression: str  # sympy objective as a string; "x" for a linear single-observable problem
    observables: Dict[str, Tuple[List[str], List[float]]]  # {symbol_name: ([term_strings], [coefficients])}
    max_time: Optional[float] = None
    seed: Optional[int] = None
    initial_parameters: Optional[List[float]] = None
    options: Optional[dict] = None
    pretrain_type: PretrainingJobType = PretrainingJobType.PRETRAIN

    # Populated after job finishes
    result_vector: Optional[List[float]] = None  # optimized weights for pretrain, or gradient vector for gradient
    loss: Optional[float] = None  # observable expectation value, only populated for gradient

    def retrieve_status(self) -> JobStatus:
        """Query backend for the job status."""
        response = cast(PretrainingJobModel, self._retrieve_status())
        self.result_vector = response.result_vector
        self.loss = response.loss
        return self.status

    def result(self) -> List | Tuple[float, List[float]] | None:
        """Return the pretraining result.

        Blocks until the job completes.

        Returns:
            For ``pretrain`` jobs: ``List[float] | None`` — optimized ansatz weights, or ``None`` if
            interrupted.
            For ``gradient`` jobs: ``Tuple[float, List[float]] | None`` — ``(loss, gradient)``
            where ``loss`` is the observable expectation value and ``gradient`` is the list of partial
            derivatives (one per ansatz parameter), or ``None`` if interrupted.

        Raises:
            Exception: If the job failed or was cancelled.
        """
        super().result()

        if self.pretrain_type == PretrainingJobType.PRETRAIN:
            return self.result_vector
        elif self.pretrain_type == PretrainingJobType.MPS_GRADIENT:
            if self.result_vector is None:
                # matches keyboard interruption behavior where no result is yet retrieved
                # and job.result() supposed to return just None
                return None
            return self.loss, self.result_vector
        else:
            raise ValueError(f"Unrecognized pretrain type: {self.pretrain_type}")

    def progress(self):
        """Display the progress widget, stream logs from the job."""
        if self.pretrain_type == PretrainingJobType.MPS_GRADIENT:
            pretrain_type_words = "GRADIENT"
        else:
            pretrain_type_words = "".join([(" " + s if s.isupper() else s) for s in self.pretrain_type.value]).strip()
            pretrain_type_words = pretrain_type_words.upper()
        self._progress(f"{pretrain_type_words} JOB PROGRESS")


class QECReferenceModel(BaseModel):
    """A bibliographic reference for a QEC code."""

    key: str | None = None
    title: str | None = None
    authors: list[str] | str | None = None
    year: int | None = None
    doi: str | None = None
    arxiv: str | None = None
    url: str | None = None
    note: str | None = None


class QECCodeModel(BaseModel):
    """A code of the Haiqu QEC code library, as returned by ``haiqu.get_qec_code`` and ``haiqu.list_qec_codes``.

    A code in the ``"full"`` tier can be passed to ``haiqu.qec_compile`` and ``haiqu.qec_run``
    either by its slug or as this model. Which logical operations a code supports and how they are
    implemented is defined by the code's ``.qecx`` file and shown in the code library on the
    `Haiqu dashboard <https://dashboard.haiqu.ai>`__.

    Attributes:
        slug (str): Unique identifier of the code, used to refer to it in ``haiqu.get_qec_code``,
            ``haiqu.qec_compile`` and ``haiqu.qec_run``.
        name (str): Display name of the code.
        family (str): Slug of the code family, as used by the ``family`` filter of
            ``haiqu.list_qec_codes``.
        sub_family (str): Slug of the sub-family within the code family, ``""`` when the code has
            none.
        code_type (str): Type of the code: ``"css"``, ``"stabilizer"``, ``"subsystem_css"`` or
            ``"subsystem_stabilizer"``.
        n (int | None): Number of physical qubits, ``None`` when not available.
        k (int | None): Number of logical qubits, ``None`` when not available.
        d (int | dict | None): Code distance. For a code whose X and Z distances differ, a dict
            with the keys ``"X"`` and ``"Z"``. ``None`` when not available.
        completeness (str): Completeness tier of the code: ``"full"``, ``"compilable"`` or
            ``"metadata_only"``, as explained in
            `Completeness tiers <https://docs.haiqu.ai/core_features/qec_code_library#completeness-tiers>`__.
        description (str | None): Short description of the code, ``None`` when not available.
        stabilizers (dict | None): Stabilizer generators of the code, ``None`` when not available.
        logical_operators (dict | None): Logical operators of the code, ``None`` when not available.
        references (list | None): Literature references for the code, ``None`` when not available.
            Each reference has the optional fields ``key``, ``title``, ``authors``, ``year``,
            ``doi``, ``arxiv``, ``url`` and ``note``.
    """

    model_config = ConfigDict(from_attributes=True)

    slug: str
    name: str
    family: str
    sub_family: str = ""
    code_type: str
    n: int | None = None
    k: int | None = None
    d: int | dict | None = None
    completeness: str
    description: str | None = None
    stabilizers: dict | None = None
    logical_operators: dict | None = None
    layout_svg_url: str | None = None
    qecx_url: str | None = None
    references: list[QECReferenceModel] | None = None


class QECCodeListResponseModel(BaseModel):
    """One page of codes of the Haiqu QEC code library, as returned by ``haiqu.list_qec_codes``.

    Attributes:
        items (list[QECCodeModel]): The codes on this page, see :class:`QECCodeModel`.
        total (int): Total number of codes matching the filters, across all pages.
        page (int): Number of this page, as requested.
        page_size (int): Maximum number of codes per page, as requested.
    """

    items: list[QECCodeModel]
    total: int
    page: int
    page_size: int


class QECSubFamilyModel(BaseModel):
    """Pydantic model for a QEC code sub-family."""

    id: str
    name: str
    family: str
    description: str | None = None
    implementations: str | None = None

    model_config = ConfigDict(from_attributes=True)


class QECCustomCodeSubmitModel(BaseModel):
    """Payload to store a custom code: a QECX file supplied by the user, kept in an experiment."""

    experiment_id: str
    name: str  # file name the custom code's slug is derived from
    content: str  # base64-encoded bytes of the QECX file


class QECCustomCodeModel(BaseModel):
    """A custom code stored in an experiment. The file content itself is never returned."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    slug: str  # used as `code_slug`, like the slug of a global code
    name: str
    hash: str  # SHA-256 hex digest of the file content
    experiment_id: str
    creation_date: datetime


class QECCustomCodeListItemModel(QECCustomCodeModel):
    """A custom code in the list of the user's custom codes, with the size of its file. The content is never returned."""

    size_bytes: int  # size of the stored QECX file


class QECNoiseModel(BaseModel):
    """Uniform noise parameters for a QEC run.

    A plain dict with the keys ``p1q``, ``p2q`` and ``p_meas`` is accepted wherever a noise model
    is. Where each noise channel is applied is explained in
    `Noise model <https://docs.haiqu.ai/core_features/qec_noise_models#noise-model>`__.

    Attributes:
        p1q (float): Depolarizing probability of single-qubit gates, in ``[0, 1]``.
        p2q (float): Depolarizing probability of two-qubit gates, in ``[0, 1]``.
        p_meas (float): Probability that a measurement outcome is flipped, in ``[0, 1]``.
    """

    p1q: float = Field(ge=0.0, le=1.0, description="Single-qubit gate depolarizing probability")
    p2q: float = Field(ge=0.0, le=1.0, description="Two-qubit gate depolarizing probability")
    p_meas: float = Field(ge=0.0, le=1.0, description="Measurement flip probability")


class QECCompileSubmitModel(BaseModel):
    """QEC compilation submit payload data model."""

    experiment_id: str
    circuit_ids: list = []
    code_slug: str
    compilation_options: Optional[dict] = {}
    name: Optional[str] = ""
    description: Optional[str] = ""


# The QEC workers write a failed job's error after this line in the job's logs.
QEC_ERROR_MARKER = "QEC job error:"


def _qec_job_error_text(logs: str | None) -> str:
    """The error part of a QEC job's logs: what follows the last error marker, or all logs without one."""
    if logs and QEC_ERROR_MARKER in logs:
        return logs.rsplit(QEC_ERROR_MARKER, 1)[1].strip()
    return (logs or "").strip()


class _QECJobErrorsMixin:
    """Raise JobFailedError and JobCancelledError, with the error part of the logs, from a QEC job's ``result``."""

    def _failed_error(self) -> Exception:
        return exceptions.JobFailedError(
            f"QEC job {self.id} failed: {_qec_job_error_text(self.logs) or 'the service reported no details.'}",
            job_id=self.id,
            logs=self.logs,
        )

    def _cancelled_error(self) -> Exception:
        reason = _qec_job_error_text(self.logs) if self.logs and QEC_ERROR_MARKER in self.logs else ""
        message = f"QEC job {self.id} was cancelled" + (f": {reason}" if reason else ".")
        return exceptions.JobCancelledError(message, job_id=self.id, logs=self.logs)


class QECCompilationJobModel(_QECJobErrorsMixin, BaseJobModel):
    """Job that compiles logical circuits to a QEC code, as returned by ``haiqu.qec_compile``.

    Call :meth:`result` to wait for the job to finish and obtain the compiled circuits.

    Attributes:
        id (str): ID of the job, for retrieving it later with ``haiqu.get_job``.
        status (JobStatus): Status of the job when it was last checked.
        circuit_ids (list): IDs of the submitted logical circuits.
        code_slug (str): Slug of the target QEC code, as given in ``code``.
        compilation_options (dict): The compilation options exactly as given to
            ``haiqu.qec_compile``, ``{}`` when none were given.
        compiled_circuit_ids (list | None): IDs of the compiled circuits, available once the job
            has finished, ``None`` until then.
    """

    circuit_ids: list
    code_slug: str
    compilation_options: dict

    # Populated after job finishes, list of circuit IDs
    compiled_circuit_ids: Optional[list] = None

    def retrieve_status(self) -> JobStatus:
        """
        Query backend for the job status.
        """
        response = cast(QECCompilationJobModel, self._retrieve_status())
        self.compiled_circuit_ids = response.compiled_circuit_ids

        return self.status

    def result(self) -> CircuitModel | list[CircuitModel] | None:
        """Wait for the job to finish and return the compiled circuits.

        The call blocks until the job has finished, checking its status every few seconds, with no
        timeout. Interrupting the wait (for example with Ctrl+C) returns ``None`` without
        cancelling the job; call :meth:`result` again to resume waiting. The job can also be
        retrieved later by its ID with ``haiqu.get_job``.

        Each compiled circuit carries a ``qec`` field (see :class:`QECCircuitInfoModel`) and can
        be passed to ``haiqu.qec_run``.

        Returns:
            CircuitModel | list[CircuitModel] | None: The compiled circuit when the job produced
            one, otherwise a list of the compiled circuits. ``None`` if the wait was interrupted.

        Raises:
            haiqu.sdk.exceptions.JobFailedError: If the job failed. The message describes the problem,
                and the exception's ``logs`` holds all log messages of the job.
            haiqu.sdk.exceptions.JobCancelledError: If the job was cancelled, by the user or because it
                exceeded the time limit of 30 minutes, which the message then says.
        """
        super().result()

        if self.compiled_circuit_ids is None:
            return None
        compiled = [self._client.get_circuit(circuit_id=c_id) for c_id in self.compiled_circuit_ids]
        if len(compiled) == 1:
            return compiled[0]
        return compiled

    def progress(self):
        """Display a progress widget for the job and stream its log messages."""
        self._progress("QEC COMPILATION JOB PROGRESS")


class QECRunSubmitModel(BaseModel):
    """QEC noisy-sampler run submit payload data model."""

    experiment_id: str
    circuit_ids: list = []
    shots: int = Field(ge=1, description="Number of measurement shots (must be >= 1)", default=1024)
    noise: QECNoiseModel
    sampler: str = "stim"
    decoder: str = "auto"
    seed: Optional[int] = Field(default=None, ge=0, description="Random seed (must be >= 0 if provided)")
    # Selects which labeled boxes of the compiled circuit receive noise; `None` applies noise
    # everywhere.
    toggles: Optional[dict] = None
    # Target code for circuits that are not already QEC-compiled; the service compiles them on the
    # fly. Ignored for already-compiled circuits (which carry their own `qec` metadata).
    code_slug: Optional[str] = None
    compilation_options: Optional[dict] = {}
    name: Optional[str] = ""
    description: Optional[str] = ""


class QECRunResultModel(BaseModel):
    """Decoded result of a QEC run for one circuit.

    How to read the counts and the logical error rate is explained in
    `Reading results <https://docs.haiqu.ai/core_features/qec_results#reading-results>`__.

    Attributes:
        counts (dict[str, int]): Decoded counts of the circuit's classical bits in the logical
            frame, keyed by bitstring in Qiskit's convention: one space-separated group per
            classical register, the first register rightmost, and bit 0 rightmost within its
            group.
        logical_error_rate (float): Fraction of the shots the decoder got wrong. The precise
            definition is given in
            `Reading results <https://docs.haiqu.ai/core_features/qec_results#reading-results>`__.
        shots (int): Number of shots.
        decoder (str): The decoder actually used, with ``"auto"`` resolved to its concrete
            choice.
        code_slug (str): Slug of the QEC code the circuit was compiled to.
        decoded_degrees_of_freedom (int | None): Number of logical outcomes, or deterministic
            combinations of them, that the decoder predicts. ``0`` means none could be decoded, and
            ``logical_error_rate`` is then ``0.0`` by convention. ``None`` for results of jobs that
            ran before this was reported.
    """

    counts: dict[str, int]
    logical_error_rate: float
    shots: int
    decoder: str
    code_slug: str
    decoded_degrees_of_freedom: Optional[int] = None


class QECRunJobModel(_QECJobErrorsMixin, BaseJobModel):
    """Job that samples circuits under noise and decodes the outcomes, as returned by ``haiqu.qec_run``.

    Call :meth:`result` to wait for the job to finish and obtain the decoded results.

    Attributes:
        id (str): ID of the job, for retrieving it later with ``haiqu.get_job``.
        status (JobStatus): Status of the job when it was last checked.
        circuit_ids (list): IDs of the submitted circuits.
        shots (int): Number of shots per circuit.
        noise (QECNoiseModel): The noise model of the run.
        sampler (str): The requested sampler.
        decoder (str): The requested decoder, possibly ``"auto"``. The decoder actually used is
            reported on each result.
        seed (int | None): The random seed, ``None`` when none was given.
        toggles (dict | None): The selection of where noise is applied, ``None`` when noise is
            applied everywhere. The integer qubit indices of ``"qubit_gate_overrides"`` come back
            as strings.
        code_slug (str | None): Slug of the QEC code given in ``code`` for compiling circuits
            during the run, ``None`` when none was given.
        compilation_options (dict): The compilation options given for compiling circuits during
            the run.
        qec_results (list[QECRunResultModel] | None): One decoded result per circuit, available
            once the job has finished, ``None`` until then.
    """

    circuit_ids: list
    shots: int
    noise: QECNoiseModel
    sampler: str
    decoder: str
    seed: Optional[int] = None
    toggles: Optional[dict] = None
    code_slug: Optional[str] = None
    compilation_options: Optional[dict] = {}

    # Populated after job finishes, one entry per circuit
    qec_results: Optional[list[QECRunResultModel]] = None

    def retrieve_status(self) -> JobStatus:
        """
        Query backend for the job status.
        """
        response = cast(QECRunJobModel, self._retrieve_status())
        self.qec_results = response.qec_results

        return self.status

    def result(self) -> QECRunResultModel | list[QECRunResultModel] | None:
        """Wait for the job to finish and return the decoded results.

        The call blocks until the job has finished, checking its status every few seconds, with no
        timeout. Interrupting the wait (for example with Ctrl+C) returns ``None`` without
        cancelling the job; call :meth:`result` again to resume waiting. The job can also be
        retrieved later by its ID with ``haiqu.get_job``.

        Returns:
            QECRunResultModel | list[QECRunResultModel] | None: The result of the circuit when the
            job ran one circuit, otherwise a list with one result per circuit. ``None`` if the wait
            was interrupted.

        Raises:
            haiqu.sdk.exceptions.JobFailedError: If the job failed. The message describes the problem,
                and the exception's ``logs`` holds all log messages of the job.
            haiqu.sdk.exceptions.JobCancelledError: If the job was cancelled, by the user or because it
                exceeded the time limit of 12 hours, which the message then says.
        """
        super().result()

        if self.qec_results is not None and len(self.qec_results) == 1:
            return self.qec_results[0]
        return self.qec_results

    def progress(self):
        """Display a progress widget for the job and stream its log messages."""
        self._progress("QEC RUN JOB PROGRESS")


JOB_MODELS = (
    AnalyticsJobModel
    | BaseJobModel
    | DataLoadingJobModel
    | HybridJobModel
    | LocalJobModel
    | RunJobModel
    | StateCompressionJobModel
    | TranspilationJobModel
    | VariationalJobModel
    | PretrainingJobModel
    | SKQDJobModel
    | TomographyJobModel
    | QECCompilationJobModel
    | QECRunJobModel
)
