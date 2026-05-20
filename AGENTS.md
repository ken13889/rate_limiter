# AGENTS
Make sure to avoid fallbacks to legacy code and avoid backward compatibility. We are in development and can break things. The code should be clean and straightforward, without unnecessary abstractions or support for old versions. Focus on the current requirements and use modern practices.

This repository keeps its project-local agent skills under `.claude/skills/`.

## Using Skills

- Start with the smallest skill that matches the task instead of loading broad repo context.
- Check `.claude/skills/README.md` for the current skill tree and pick the closest leaf skill.
- Read the skill's `SKILL.md` first. Only load files under `references/` when the task needs deeper detail.
- Prefer existing skills over ad hoc repo exploration when the task matches a documented workflow.

## Skill Maintenance Rule

Keep the skill pack in sync with the codebase.

- If a feature is added, add a new leaf skill or extend the narrowest existing skill that owns that feature.
- If a feature is changed, update the affected `SKILL.md`, its references, and `.claude/skills/README.md` if the tree changed.
- If a feature is removed, remove or rewrite the stale skill content so the pack never documents dead behavior.
- Keep skills small and composable. Add new leaf skills instead of turning one skill into a broad catch-all.

## Skill Authoring Rules

- Folder name and frontmatter `name` must match exactly.
- Every skill must have a clear, keyword-rich `description`.
- Keep `SKILL.md` lightweight and place deeper material in `references/`.
- Prefer references to real repo entrypoints, tests, README sections, and cookbook examples.

## After Updating Skills

- Re-check `.claude/skills/README.md` so the skill tree matches the actual pack.
- Validate that every skill still has valid frontmatter and that folder names still match skill names.
- Treat stale skill docs as a bug: skills should change with the code, not after the fact.