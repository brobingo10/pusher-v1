import os
from contextlib import contextmanager
from hashlib import file_digest
from pathlib import Path
import torch
from .anharmonic import PROBE_FLOW_FORMAT, PROBE_SETTINGS
from .flow_matching import FLOW_MODULES, FLOW_SETTINGS, FlowMatchingGenerator
from .phonon_diffusion import AdapterConfig
from .joint_flow import JOINT_FORMAT, JOINT_SETTINGS, JointFlow
from .saddle_modes import MODE_FEATURES
from .soft_mode_flow import MODE_FLOW_FORMAT, MODE_FLOW_SETTINGS, SoftModeFlow
from .tace_encoder import TACE_SHA256, TACEEncoder


WEIGHTS_SHA256 = "01d88b79001a81eae54e6cd635abaf48643f4c6310a197544205ec75f7b5200d"

TACE_FLOW_FORMAT = "pusher-tace-flow-v1"
SPECIES_FLOW_FORMAT = "pusher-species-control-v1"


FLOW_CUDA_NUMERICS = dict(deterministic_algorithms=True, cublas_workspace_config=":4096:8")


@contextmanager
def flow_numerics(device):
    """Use reproducible CUDA reductions/GEMMs for this flow run, restoring the caller's settings."""
    if device.type != "cuda":
        yield
        return
    workspace_key = "CUBLAS_WORKSPACE_CONFIG"
    previous_workspace = os.environ.get(workspace_key)
    previous_mode = torch.get_deterministic_debug_mode()
    try:
        os.environ[workspace_key] = FLOW_CUDA_NUMERICS["cublas_workspace_config"]
        torch.use_deterministic_algorithms(True)
        yield
    finally:
        torch.set_deterministic_debug_mode(previous_mode)
        if previous_workspace is None:
            os.environ.pop(workspace_key, None)
        else:
            os.environ[workspace_key] = previous_workspace


def load_flow(path, protocol, device):
    state = torch.load(path, weights_only=True, map_location="cpu")
    if (state["format"] != "pusher-inference-v1" or state["reference_protocol"] != protocol
            or state["flow_settings"] != FLOW_SETTINGS or state["mode_features"] != list(MODE_FEATURES)):
        raise ValueError("Checkpoint and inference protocol disagree")
    weights = state["modules"]
    embedding = torch.nn.Embedding.from_pretrained(weights["backbone"]["weight"])
    model = FlowMatchingGenerator(embedding, AdapterConfig(**state["adapter_config"]))
    for name in FLOW_MODULES:
        getattr(model, name).load_state_dict(weights[name], strict=True)
    return model.to(device).eval()


def species_control(config):
    """Use just the frozen species table from the published checkpoint, with fresh Pusher weights."""
    path = Path(__file__).resolve().parents[1] / "pusher_model/weights/flow.pt"
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != WEIGHTS_SHA256:
            raise ValueError("Expected the released Pusher checkpoint for the species table")
        stream.seek(0)
        weights = torch.load(stream, weights_only=True, map_location="cpu")["modules"]["backbone"]
    return FlowMatchingGenerator(torch.nn.Embedding.from_pretrained(weights["weight"]), config)


# Even inside an inference-only caller, TACE must retain ordinary weights
# to differentiate probe energies with respect to the displaced positions.
@torch.inference_mode(False)
def load_snapshot_flow(path, tace_checkpoint, device="cpu"):
    """Restore a TACE flow, signed force variant, or matched control."""
    state = torch.load(path, weights_only=True, map_location="cpu")
    formats = (TACE_FLOW_FORMAT, SPECIES_FLOW_FORMAT, MODE_FLOW_FORMAT, PROBE_FLOW_FORMAT, JOINT_FORMAT)
    if (state.get("format") not in formats
            or state["tace_sha256"] != TACE_SHA256
            or state["flow_settings"] != FLOW_SETTINGS or state["mode_features"] != list(MODE_FEATURES)):
        raise ValueError("Checkpoint is incompatible with this TACE flow")
    config = AdapterConfig(**state["adapter_config"])
    if state["format"] == JOINT_FORMAT:
        if state.get("joint_settings") != JOINT_SETTINGS:
            raise ValueError("Joint coefficient transport settings disagree")
        model = JointFlow(TACEEncoder(tace_checkpoint), config, folded=state["plan"].get("folded", False))
    elif state["format"] in (MODE_FLOW_FORMAT, PROBE_FLOW_FORMAT):
        if state["mode_flow_settings"] != MODE_FLOW_SETTINGS:
            raise ValueError("Soft-mode transport settings disagree")
        force_probes = None
        if state["format"] == PROBE_FLOW_FORMAT:
            plan = state["plan"]
            force_probes = plan.get("force_probes")
            if (force_probes not in ("measured", "masked")
                    or plan.get("probes", {}).get("force_response") != PROBE_SETTINGS):
                raise ValueError("Incompatible signed force probe settings")
        model = SoftModeFlow(TACEEncoder(tace_checkpoint), config, force_probes=force_probes)
    elif state["format"] == SPECIES_FLOW_FORMAT:
        if state["plan"]["species_checkpoint_sha256"] != WEIGHTS_SHA256:
            raise ValueError("Mismatched species table")
        model = species_control(config)
    else:
        model = FlowMatchingGenerator.from_tace(tace_checkpoint, config)
    for name in ("adapter", "velocity"):
        getattr(model, name).load_state_dict(state["modules"][name], strict=True)
    return model.to(device).eval()
