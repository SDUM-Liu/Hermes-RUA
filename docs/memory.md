# Memory

Hermes supplies general user/agent memory, history search and compression. The embodied SQLite database adds episodes, time-ordered events, typed memories, skill revisions, trials, rehearsals, signed evaluations and activation history. Procedural text lives in revisions. The memories table stores semantic notes, reflections and failure explanations with episode provenance.

embodied_recall retrieves at most twenty matching experiences across sessions. It uses case-insensitive substring matching. The events tool returns a bounded recent window; durable events remain available in SQLite. Observation refs resolve only in their original episode, and digest checks detect changed frame bytes.
