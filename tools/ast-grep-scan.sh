#!/usr/bin/env sh
# Run ast-grep scan via uv

uv run --dev ast-grep scan "$@"
exit_code=$?
if [ "$exit_code" -ne 0 ]; then
  printf '\n%s\n' "ast-grep found issues. To auto-fix run:" >&2
  printf '  uv run --dev ast-grep scan --update-all && fix\n' >&2
fi
exit "$exit_code"
