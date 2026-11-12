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


def rag_answer_workflow() -> Workflow:
    """'Partial' pattern: retrieve facts -> answer -> ground-check -> finalize
    (a RAG shape, but with the 'retrieved' facts produced inline, no vector store)."""
    return Workflow(
        name="rag_answer",
        system=(
            "A RETRIEVER lists relevant facts and an ANSWERER writes grounded "
            "answers using only those facts. Be concise and concrete."
        ),
        steps=[
            Step("retrieve", "RETRIEVER: list 5 facts a buyer needs to evaluate: {task}"),
            Step("answer", "ANSWERER: write a 4-sentence answer using only those facts."),
            Step("ground", "CHECKER: flag any sentence not supported by the listed facts."),
            Step("finalize", "ANSWERER: produce the final grounded answer."),
        ],
        dataset=TOPICS,
    )


def router_solver_workflow() -> Workflow:
    """'Partial' pattern: classify the problem, then a specialist solves it."""
    return Workflow(
        name="router_solver",
        system=(
            "A ROUTER classifies the dominant challenge, then a SPECIALIST solves "
            "for that class. Keep every turn terse."
        ),
        steps=[
            Step(
                "classify",
                "ROUTER: classify the dominant challenge for {task} as technical, "
                "market, or regulatory. State the class and one reason.",
            ),
            Step("recommend", "SPECIALIST: give 3 recommendations for that challenge class."),
            Step("detail", "SPECIALIST: detail the top recommendation in 3 sentences."),
            Step("memo", "EDITOR: present it as a short action memo."),
        ],
        dataset=TOPICS,
    )


def map_reduce_summarize_workflow() -> Workflow:
    """'Compilable' pattern: summarize separate aspects (map) then combine (reduce)."""
    return Workflow(
        name="map_reduce_summarize",
        system=(
            "Summarize one aspect per turn, then combine the summaries. Use tight "
            "bullets; do not repeat earlier bullets."
        ),
        steps=[
            Step("needs", "Summarize the USER NEEDS for: {task} in 2 bullets."),
            Step("tech", "Summarize the TECHNICAL REQUIREMENTS in 2 bullets."),
            Step("risks", "Summarize the TOP RISKS in 2 bullets."),
            Step("reduce", "Combine the three summaries into one coherent overview."),
            Step("polish", "Tighten the overview to 4 sentences."),
        ],
        dataset=TOPICS,
    )


def self_correct_extraction_workflow() -> Workflow:
    """'Compilable' pattern (extraction-retries): extract -> validate -> correct."""
    return Workflow(
        name="self_correct_extraction",
        system=(
            "Extract a structured spec, then validate and correct it. Fields must "
            "be specific and non-empty. Be precise."
        ),
        steps=[
            Step(
                "extract",
                "Extract a spec for {task} with fields: name, target_user, "
                "core_feature, success_metric.",
            ),
            Step("validate", "VALIDATOR: check each field is specific; list any problems."),
            Step("correct", "Fix the flagged fields (leave good ones unchanged)."),
            Step("finalize", "Output the final 4-field spec."),
        ],
        dataset=TOPICS,
    )


def research_report_workflow() -> Workflow:
    """'Partial' pattern: outline -> write sections -> review (a research shape)."""
    return Workflow(
        name="research_report",
        system=(
            "Produce a short structured brief: outline first, then write each "
            "section, then review. Build on prior turns; keep sections tight."
        ),
        steps=[
            Step("outline", "Outline a 3-section brief for: {task} (name the sections)."),
            Step("sec1", "Write section 1 in 3 sentences."),
            Step("sec2", "Write section 2 in 3 sentences."),
            Step("sec3", "Write section 3 in 3 sentences."),
            Step("review", "Review for gaps and give the final polished brief."),
        ],
        dataset=TOPICS,
    )


def debate_resolve_workflow() -> Workflow:
    """'Partial' pattern: advocate vs. skeptic, then a judge resolves."""
    return Workflow(
        name="debate_resolve",
        system=(
            "An ADVOCATE and a SKEPTIC argue a decision, then a JUDGE resolves it. "
            "Each turn is short and non-repetitive."
        ),
        steps=[
            Step("pro", "ADVOCATE: the 3 strongest reasons to build {task}."),
            Step("con", "SKEPTIC: the 3 strongest reasons NOT to build it."),
            Step("rebut", "ADVOCATE: rebut the skeptic's single strongest point."),
            Step("verdict", "JUDGE: weigh both sides; give a go/no-go with one reason."),
        ],
        dataset=TOPICS,
    )


def code_review_fix_workflow() -> Workflow:
    """'Partial' pattern: propose an artifact -> review -> revise (no code exec)."""
    return Workflow(
        name="code_review_fix",
        system=(
            "Propose a simple data model, then review and revise it. Entities must "
            "be concrete. Keep each turn brief."
        ),
        steps=[
            Step("design", "Propose a data model (3-5 entities) for: {task}."),
            Step("review", "REVIEWER: find 3 design flaws or missing entities."),
            Step("revise", "Revise the data model to fix them."),
            Step("finalize", "Give the final entity list, one line each."),
        ],
        dataset=TOPICS,
    )


WORKFLOWS = {
    wf.name: wf
    for wf in (
        reflection_workflow(),
        collaboration_workflow(),
        plan_execute_workflow(),
        rag_answer_workflow(),
        router_solver_workflow(),
        map_reduce_summarize_workflow(),
        self_correct_extraction_workflow(),
        research_report_workflow(),
        debate_resolve_workflow(),
        code_review_fix_workflow(),
    )
}

# The 7 workflows added in the second measurement batch (30 examples each).
BATCH2 = [
    "rag_answer",
    "router_solver",
    "map_reduce_summarize",
    "self_correct_extraction",
    "research_report",
    "debate_resolve",
    "code_review_fix",
]
