# Compute Kombinat - repository context

The repository is mapped as a System Map. Source code remains in its existing locations. The `map/` folder records verified nouns, real movements and first-order change impact.

## Map entry

Read [map/AGENTS.md](map/AGENTS.md), then open only the object or process card for the change being made.

## Source of truth

Code and tests own behavior. The map cites source paths and never replaces them. Generated reports in `audit_current/` are products of validation runs.

## Checks

Run `python -I map/_tools/links.py` from the repository root after map edits. Run the relevant repository test suite before changing source behavior.
