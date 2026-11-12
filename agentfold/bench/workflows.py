"""Representative single-model workflows for Phase 1 measurement.

These are **self-contained structural reproductions** of the compilable/partial
patterns from the Phase 0 survey (reflection loop; two-agent collaboration;
plan-and-execute). They deliberately use NO external tools (web search, vector
stores, code exec) so the measurement isolates the one thing Phase 1 claims to
save: re-sent overlapping context vs. a cached growing conversation. They are
NOT the exact tutorial graphs (those need Pinecone/Tavily/etc.); docs/
phase1_results.md states this limitation plainly.

Phase 2 replaces these hand-written workflows with the real IR + LangGraph
importer. For now a Phase-1 workflow is just a shared system prompt + an ordered
list of role "steps" + a small dataset of task inputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Step:
    """One agent turn: a short label and the instruction appended at this step."""

    label: str
    instruction: str


@dataclass(frozen=True)
class Workflow:
    name: str
    system: str
    steps: list[Step]
    dataset: list[str] = field(default_factory=list)


# ~30 short, generic task inputs reused across workflows (kept short to bound
# cost; content is neutral).
TOPICS: list[str] = [
    "a mobile app that reminds elderly users to take medication",
    "a tool that summarizes long PDF contracts for small businesses",
    "a browser extension that blocks distracting websites during work hours",
    "a marketplace connecting local farmers directly with restaurants",
    "a service that auto-generates unit tests for Python functions",
    "a dashboard that tracks household energy usage in real time",
    "a platform for scheduling and sharing community sports fields",
    "an app that turns handwritten notes into searchable text",
    "a system that routes customer support tickets to the right team",
    "a tool that detects plagiarism in student essays",
    "a service that recommends recipes based on fridge contents",
    "an app that helps commuters carpool to the same office park",
    "a plugin that flags insecure dependencies in a code repository",
    "a platform for booking last-minute dentist appointments",
    "a tool that converts spreadsheets into interactive charts",
    "an app that coaches runners through interval training",
    "a service that translates technical docs into plain language",
    "a system that monitors air quality across a city's neighborhoods",
    "an app that splits group travel expenses fairly",
    "a tool that generates accessibility reports for websites",
    "a platform matching volunteers with local nonprofits",
    "an app that tracks personal carbon footprint from purchases",
    "a service that auto-captions short videos for social media",
    "a tool that reviews resumes against a job description",
    "an app that reminds gardeners when to water each plant",
    "a system that forecasts inventory needs for a small cafe",
    "a platform for peer tutoring between university students",
    "a tool that cleans and deduplicates messy contact lists",
    "an app that suggests stretches for people at standing desks",
    "a service that archives and searches a team's chat history",
]


def reflection_workflow() -> Workflow:
    """Clean 'compilable' pattern: a draft/critique/revise reasoning loop."""
    return Workflow(
        name="reflection",
        system=(
            "You are a careful product strategist. Work in short, concrete bullet "
            "points. Build on the conversation so far rather than repeating it."
        ),
        steps=[
            Step("draft", "Draft a one-paragraph product concept for: {task}"),
            Step("critique", "Critique the draft above: list its 3 biggest weaknesses."),
            Step("revise", "Revise the concept to address those weaknesses."),
            Step("critique2", "Critique the revision: what single risk remains?"),
            Step("finalize", "Give the final concept in 3 bullets, addressing that risk."),
        ],
        dataset=TOPICS,
    )


def collaboration_workflow() -> Workflow:
    """'Partial' pattern: two roles (researcher, writer) alternating."""
    return Workflow(
        name="collaboration",
        system=(
            "Two collaborators work on one brief: a RESEARCHER who lists facts and "
            "constraints, and a WRITER who turns them into copy. Be concise."
        ),
        steps=[
            Step("research", "RESEARCHER: list 4 key facts/constraints for: {task}"),
            Step("write", "WRITER: draft a 3-sentence pitch from those facts."),
            Step("research2", "RESEARCHER: add 2 facts the pitch missed."),
            Step("write2", "WRITER: revise the pitch to include them."),
        ],
        dataset=TOPICS,
    )


def plan_execute_workflow() -> Workflow:
    """'Partial' pattern: planner -> execute steps -> replan/summarize."""
    return Workflow(
        name="plan_execute",
        system=(
            "You plan then execute. Keep a running plan and update it as you go. "
            "Be terse and concrete."
        ),
        steps=[
            Step("plan", "Make a 3-step plan to design: {task}"),
            Step("exec1", "Execute step 1 of the plan in 2 sentences."),
            Step("exec2", "Execute step 2 in 2 sentences."),
            Step("exec3", "Execute step 3 in 2 sentences."),
            Step("summary", "Summarize the result and note one follow-up."),
        ],
        dataset=TOPICS,
    )


WORKFLOWS = {
    wf.name: wf
    for wf in (
        reflection_workflow(),
        collaboration_workflow(),
        plan_execute_workflow(),
    )
}
