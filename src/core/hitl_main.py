"""
Top-level entry point for HITL interactive applications.

Dispatches to **headed** (local GUI window) or **headless** (WebSocket
server) mode based on the configuration.  This mirrors the
``habitat-hitl`` framework's ``hitl_main`` function which orchestrates
driver creation, rendering, and the simulation loop.

Usage::

    from src.core.hitl_main import hitl_main

    hitl_main(config, create_app_state_fn=MyStateMachine)

Headed mode:
    Opens a desktop window, renders each frame, and processes local
    keyboard/mouse input.

Headless mode:
    Runs without a display, communicating with remote browser clients
    over WebSockets.  Useful for cloud-deployed studies.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, Optional, Type

from omegaconf import DictConfig

from src.app_states.app_service import AppService
from src.app_states.app_state_abc import AppState
from src.core.config_loader import get_hitl_section, validate_config
from src.core.lab_driver import LabDriver
from src.recording.step_recorder import NullRecorder, StepRecorder

logger = logging.getLogger(__name__)


def hitl_main(
    app_config: DictConfig,
    create_app_state_fn: Optional[Callable[[AppService], AppState]] = None,
) -> Dict[str, Any]:
    """Run a HITL interactive session.

    This is the primary public API.  It validates the config, selects
    headed vs. headless mode, creates the driver, and enters the
    simulation loop.

    Args:
        app_config: Fully composed application config (see
            :func:`src.core.config_loader.load_hitl_config`).
        create_app_state_fn: Optional factory that receives an
            :class:`~src.app_states.app_service.AppService` and returns
            an :class:`~src.app_states.app_state_abc.AppState`.  If
            ``None``, a default pass-through state is used.

    Returns:
        Summary dict with session statistics (episodes completed,
        total frames, etc.).
    """
    validate_config(app_config)
    hitl_config = get_hitl_section(app_config)

    headless = hitl_config.get("experimental", {}).get("headless", {})
    do_headless = headless.get("do_headless", False)

    if do_headless:
        logger.info("Starting in HEADLESS mode (no GUI window).")
        return _hitl_headless_main(app_config, hitl_config, create_app_state_fn)
    else:
        logger.info("Starting in HEADED mode (local GUI window).")
        return _hitl_headed_main(app_config, hitl_config, create_app_state_fn)


# ---------------------------------------------------------------------------
# Headed mode
# ---------------------------------------------------------------------------

def _hitl_headed_main(
    app_config: DictConfig,
    hitl_config: DictConfig,
    create_app_state_fn: Optional[Callable[[AppService], AppState]],
) -> Dict[str, Any]:
    """Run the headed (GUI) simulation loop.

    Creates a :class:`LabDriver`, enters a frame loop at the configured
    target SPS, and delegates per-frame work to
    :meth:`LabDriver.sim_update`.
    """
    target_sps = hitl_config.get("target_sps", 30)
    frame_dt = 1.0 / target_sps

    driver = LabDriver(
        config=app_config,
        hitl_config=hitl_config,
        create_app_state_fn=create_app_state_fn,
    )

    logger.info(
        "Headed session started — window %dx%d @ %d SPS",
        hitl_config.window.width,
        hitl_config.window.height,
        target_sps,
    )

    total_frames = 0
    session_start = time.time()

    try:
        while not driver.should_exit:
            frame_start = time.time()

            post_sim = driver.sim_update(dt=frame_dt)

            total_frames += 1
            if total_frames % 300 == 0:
                elapsed = time.time() - session_start
                logger.info(
                    "Frame %d | elapsed %.1fs | avg FPS %.1f",
                    total_frames,
                    elapsed,
                    total_frames / elapsed if elapsed > 0 else 0,
                )

            # Simple frame-rate limiter
            frame_elapsed = time.time() - frame_start
            sleep_time = frame_dt - frame_elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        logger.info("Session interrupted by user.")
    finally:
        driver.close()

    session_duration = time.time() - session_start
    summary = {
        "mode": "headed",
        "total_frames": total_frames,
        "session_duration_s": round(session_duration, 2),
        "episodes_completed": driver.episodes_completed,
    }
    logger.info("Session ended: %s", summary)
    return summary


# ---------------------------------------------------------------------------
# Headless mode
# ---------------------------------------------------------------------------

def _hitl_headless_main(
    app_config: DictConfig,
    hitl_config: DictConfig,
    create_app_state_fn: Optional[Callable[[AppService], AppState]],
) -> Dict[str, Any]:
    """Run the headless (server) simulation loop.

    Similar to headed mode but without a display window.  Communicates
    with remote clients via the networking subsystem.  Exits after
    ``exit_after`` seconds (if configured) or when the driver signals
    completion.
    """
    headless_cfg = hitl_config.get("experimental", {}).get("headless", {})
    target_fps = headless_cfg.get("target_fps", 30)
    exit_after = headless_cfg.get("exit_after", None)
    frame_dt = 1.0 / target_fps

    driver = LabDriver(
        config=app_config,
        hitl_config=hitl_config,
        create_app_state_fn=create_app_state_fn,
    )

    logger.info(
        "Headless session started — target FPS %d | exit_after=%s",
        target_fps,
        exit_after,
    )

    total_frames = 0
    session_start = time.time()

    try:
        while not driver.should_exit:
            frame_start = time.time()

            driver.sim_update(dt=frame_dt)
            total_frames += 1

            # Check exit-after timeout
            if exit_after is not None:
                elapsed = time.time() - session_start
                if elapsed >= exit_after:
                    logger.info("exit_after reached (%.1fs). Stopping.", elapsed)
                    break

            frame_elapsed = time.time() - frame_start
            sleep_time = frame_dt - frame_elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        logger.info("Headless session interrupted by user.")
    finally:
        driver.close()

    session_duration = time.time() - session_start
    summary = {
        "mode": "headless",
        "total_frames": total_frames,
        "session_duration_s": round(session_duration, 2),
        "episodes_completed": driver.episodes_completed,
    }
    logger.info("Headless session ended: %s", summary)
    return summary
