"""Instruction + perceived scene -> ordered jobs (part -> seat, optionally on another part or in a pose).

The one place the plan is made. Perception hands over the parts and seats it found plus the evidence a planner may
use (part masks and calibrated cameras of the current and goal views); the planner returns
(goals, unresolved) with goals = [{"part", "seat", "on", "pose"}, ...] naming ids from `parts` and `seats`.
Today this is the rule grounding; an LLM emitting the same JSON can replace it here.
"""
from __future__ import annotations

from .see.official_grounding import ground


def plan(instruction, parts, seats, current_masks, goal_masks, current_cameras, goal_cameras):
    return ground(instruction, parts, seats, current_masks, goal_masks, current_cameras, goal_cameras)
