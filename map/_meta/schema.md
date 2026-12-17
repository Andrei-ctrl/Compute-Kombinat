# System map card schema

Object cards use YAML fields `type`, `cluster`, `universe`, `status` and `entity`. Process cards use `type`, `status`, `consumes` and `produces`.

Verified cards also require `verified_at`, containing the validation date or commit. Cards are grouped by how an editor asks for change, not by source directory.

Run `python -I map/_tools/schema_check.py` after editing cards. Run `python -I map/_tools/links.py` to validate references.
