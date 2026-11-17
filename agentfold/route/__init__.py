"""agentfold-route: a per-query compute router over agentfold (ROUTER_PROJECT.md).

Decides, per query, whether to spend a CHEAP or a FULL path. Phase 2 provides the
tiers, cheap no-LLM features, and the fixed-tier control policy; the cascade and
classifier routers build on these in later phases.
"""
