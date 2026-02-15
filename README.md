# HITL Interactive Evaluation

> Run human-in-the-loop interactive experiments where humans collaborate with or evaluate trained embodied AI agents in simulated environments.

## Overview

### What is this?

A framework for running interactive evaluation sessions where human participants control avatars inside a 3D simulated environment alongside AI agents. Humans can perform tasks like rearranging objects, navigating spaces, or collaborating with robots — all while the system records every action, observation, and metric for later analysis.

### Why use this?

Evaluating embodied AI agents on paper metrics alone misses crucial aspects of real-world performance: how well do they collaborate with humans? Do they respond naturally to human actions? Are they helpful or disruptive? This framework provides the infrastructure to answer those questions by placing real people into the loop alongside trained policies. Without it, you would need to build custom data-collection pipelines, state-management logic, controller abstractions, and serialization tooling from scratch for every experiment.

### When to use this?

Use this workflow when you need to:

- Evaluate trained embodied AI agents with real human participants
- Collect interaction data (trajectories, actions, task metrics) from human-AI sessions
- Run structured multi-phase experiments (lobby, tutorial, task, feedback)
- Deploy HITL studies either locally (desktop GUI) or remotely (headless WebSocket server)

**Example use cases:**
- Social rearrangement studies where a human and a robot agent collaboratively tidy a room
- Human preference evaluation comparing two different navigation policies
- Data collection for learning from human demonstrations in simulated environments

---

## Quick Start

### Prerequisites

- Python 3.10+
- NumPy, OmegaConf, Hydra (installed via requirements)
- PyTorch (for AI policy inference)
- Optional: `boto3` for S3 data upload

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-facebookresearch-habitat-lab-hitl-interactive-evaluation.git
cd workflow-facebookresearch-habitat-lab-hitl-interactive-evaluation
pip install -r requirements.txt
```

### Basic Usage

```bash
# Validate a config file
python scripts/validate_config.py --config config/rearrange_example.yaml

# Run a HITL session
python scripts/run_hitl.py --config config/rearrange_example.yaml

# Run headless (no GUI, for server deployment)
python scripts/run_hitl.py --config config/rearrange_example.yaml \
    --override habitat_hitl.experimental.headless.do_headless=true

# Run the minimal example
python examples/basic_session.py
```

---

## Project Structure

```
workflow-facebookresearch-habitat-lab-hitl-interactive-evaluation/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── hitl_defaults.yaml          # Framework default parameters
│   └── rearrange_example.yaml      # Example experiment config
├── src/
│   ├── __init__.py
│   ├── core/                       # Entry points and driver logic
│   │   ├── __init__.py
│   │   ├── config_loader.py        # YAML config loading & validation
│   │   ├── hitl_main.py            # Top-level entry (headed/headless)
│   │   └── lab_driver.py           # Main simulation driver
│   ├── app_states/                 # Application state management
│   │   ├── __init__.py
│   │   ├── app_state_abc.py        # Abstract state interface
│   │   ├── app_service.py          # Dependency injection container
│   │   └── state_machine.py        # Multi-phase state machine
│   ├── environment/                # Environment and agent control
│   │   ├── __init__.py
│   │   └── controllers/
│   │       ├── __init__.py
│   │       ├── gui_controller.py       # Human input controllers
│   │       └── baselines_controller.py # AI policy controllers
│   ├── recording/                  # Data capture and serialization
│   │   ├── __init__.py
│   │   ├── step_recorder.py        # Per-step hierarchical recorder
│   │   ├── session_recorder.py     # Session/episode metadata
│   │   ├── serialize_utils.py      # JSON/pickle gzip utilities
│   │   └── s3_upload.py            # Cloud storage upload
│   ├── networking/                 # Remote client management
│   │   ├── __init__.py
│   │   └── remote_client_state.py  # WebSocket client tracking
│   └── utils/
│       ├── __init__.py
│       └── episode_helper.py       # Episode selection & ordering
├── scripts/
│   ├── run_hitl.py                 # Main entry point
│   ├── export_session.py           # Export recorded data
│   └── validate_config.py          # Config validation utility
├── examples/
│   └── basic_session.py            # Minimal working example
└── tests/
    ├── __init__.py
    ├── test_config.py
    ├── test_controllers.py
    ├── test_recording.py
    └── test_state_machine.py
```

**Why this structure?**

The repository mirrors the architecture of the Habitat HITL framework with clear separation of concerns: `core/` handles the simulation loop and configuration, `app_states/` manages experiment phases using the state-machine pattern, `environment/controllers/` abstracts human vs. AI agent control, and `recording/` handles all data capture. This matches conventions in interactive evaluation and data-collection frameworks where the experiment lifecycle, agent interfaces, and data pipelines are distinct concerns that evolve independently.

---

## Configuration

Configs use a layered Hydra/OmegaConf pattern: `hitl_defaults.yaml` provides base framework parameters, and application-specific YAMLs (like `rearrange_example.yaml`) extend them.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `habitat_hitl.window.width` | GUI window width in pixels | `1280` |
| `habitat_hitl.window.height` | GUI window height in pixels | `720` |
| `habitat_hitl.target_sps` | Target simulation steps per second | `30` |
| `habitat_hitl.networking.enable` | Enable WebSocket server for remote clients | `false` |
| `habitat_hitl.networking.port` | WebSocket server port | `18000` |
| `habitat_hitl.networking.max_client_count` | Maximum simultaneous remote clients | `1` |
| `habitat_hitl.data_collection.save_episode_record` | Record per-step episode data | `false` |
| `habitat_hitl.experimental.headless.do_headless` | Run without a display window | `false` |
| `habitat_hitl.experimental.headless.exit_after` | Auto-exit after N seconds (headless) | `null` |
| `app.session.max_episodes` | Maximum episodes per session | `5` |
| `app.session.max_episode_steps` | Step limit per episode | `1500` |

Override any parameter from the command line:

```bash
python scripts/run_hitl.py --config config/rearrange_example.yaml \
    --override habitat_hitl.target_sps=60 \
               habitat_hitl.window.width=1920
```

---

## Detailed Usage

### Step-by-Step Guide

The HITL workflow runs through five stages:

**1. Application Configuration**

Compose a config by layering application-specific settings on top of framework defaults. The config specifies window parameters, networking options, agent definitions, and data-collection settings.

**2. Environment and Agent Setup**

The `LabDriver` initializes the simulation environment and creates controllers for each agent. AI-controlled agents use `BaselinesController` (wrapping a trained policy checkpoint), while human-controlled agents use `GuiController` (robot or humanoid variants).

**3. App State Machine Initialization**

The `StateMachine` manages the experiment lifecycle through phases: Lobby (wait for participants) -> LoadEpisode -> Play (main task) -> Feedback -> EndSession. Custom phase implementations can be plugged in via the `phase_map` argument.

**4. Interactive Session Execution**

The `hitl_main` function enters the frame loop. Each frame: the current `AppState` runs its logic, controllers produce actions, the environment steps, and data is recorded. Headed mode renders to a window; headless mode serves remote clients via WebSocket.

**5. Data Recording and Upload**

`StepRecorder` captures per-step data (actions, rewards, metrics). `SessionRecorder` tracks session-level metadata (timing, episode outcomes). Data is serialized to compressed JSON or pickle and optionally uploaded to S3.

### Advanced Options

**Custom state machines:** Create custom `AppStateBase` subclasses and register them in a `phase_map`:

```python
from src.app_states.state_machine import StateMachine, Phase

class MyCustomPlayState(AppStateBase):
    def __init__(self, app_service):
        super().__init__(app_service, Phase.PLAY)

    def sim_update(self, dt, post_sim_update_dict):
        # Your custom gameplay logic
        pass

sm = StateMachine(
    app_service,
    phase_map={Phase.PLAY: MyCustomPlayState, ...},
)
```

**Export recorded data:**

```bash
# Convert session recording to CSV
python scripts/export_session.py --input output/session.json.gz --format csv

# Upload to S3
S3_BUCKET=my-bucket python scripts/export_session.py \
    --input output/session.json.gz --upload-s3
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The codebase uses type hints throughout and follows standard Python conventions. All public functions and classes have docstrings with Args/Returns documentation.

---

## References

- [Habitat-Lab repository](https://github.com/facebookresearch/habitat-lab) — Source implementation
- [Habitat 3.0 paper](https://arxiv.org/abs/2310.13724) — Human-in-the-loop social embodied AI
- [Habitat documentation](https://aihabitat.org/docs/habitat-lab/) — Official docs

---

## License

This project is provided for educational and research purposes. See the [Habitat-Lab license](https://github.com/facebookresearch/habitat-lab/blob/main/LICENSE) for the original implementation terms.
