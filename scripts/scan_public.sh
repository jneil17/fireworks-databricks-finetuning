#!/usr/bin/env bash
# Leak scan for a public checkout of this repo: run ids, workspace hosts, personal paths, emails and key-shaped
# strings. Prints every hit as `rule: path:line: text` and exits 1 if there is any (0 when clean, 2 on bad usage).
#
#   scripts/scan_public.sh [dir] [--extra 'label=regex' ...]
#
# dir defaults to the repo root. --extra adds an extended regex (grep -E) as its own rule, for values that must
# never appear but can't be written in a public file (a real catalog name, an account id): pass them at run time.
# Review-only rules (WARN) print but don't fail: they match lines that are fine in context, such as AGENTS.md
# telling agents never to use `--include-value`.
set -euo pipefail

usage() { echo "usage: $0 [dir] [--extra 'label=regex' ...]" >&2; exit 2; }

DIR=""
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --extra) [ $# -ge 2 ] || usage; EXTRA+=("$2"); shift 2 ;;
    -h|--help) usage ;;
    *) [ -z "$DIR" ] || usage; DIR="$1"; shift ;;
  esac
done
DIR="${DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
[ -d "$DIR" ] || { echo "not a directory: $DIR" >&2; exit 2; }
cd "$DIR"

# Text files to scan: everything except git metadata, installed or built output, the lockfile (integrity hashes)
# and this script (it holds the patterns).
FILES=()
while IFS= read -r -d '' f; do FILES+=("${f#./}"); done < <(
  find . \( -name .git -o -name node_modules -o -path ./app/static -o -name __pycache__ -o -name .venv \
            -o -name .databricks \) -prune -o -type f ! -name package-lock.json ! -path ./scripts/scan_public.sh \
         -print0 | sort -z)
[ ${#FILES[@]} -gt 0 ] || { echo "no files under $DIR" >&2; exit 2; }

HITS=0
WARNS=0

# rule label, extended regex, optional filter (grep -vE on the `path:line:text` output) for allowed matches.
scan() {
  local label="$1" re="$2" allow="${3:-}" out
  out=$(grep -HnIE -- "$re" "${FILES[@]}" 2>/dev/null || true)
  if [ -n "$allow" ] && [ -n "$out" ]; then out=$(printf '%s\n' "$out" | grep -vE -- "$allow" || true); fi
  [ -n "$out" ] || return 0
  while IFS= read -r line; do
    printf '%s: %s\n' "$label" "${line:0:220}"
    HITS=$((HITS + 1))
  done <<< "$out"
}

# Emails: report each address (grep -o) so one allowed address doesn't hide another on the same line.
scan_emails() {
  local out
  out=$(grep -HnoIE -- '[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}' "${FILES[@]}" 2>/dev/null \
        | grep -vE ':((sales|support)@fireworks\.ai|noreply@[A-Za-z0-9.-]+|[A-Za-z0-9._%+-]+@example\.(com|org|net))$' \
        || true)
  [ -n "$out" ] || return 0
  while IFS= read -r line; do printf 'email: %s\n' "$line"; HITS=$((HITS + 1)); done <<< "$out"
}

warn() {
  local label="$1" re="$2" out
  out=$(grep -HnIE -- "$re" "${FILES[@]}" 2>/dev/null || true)
  [ -n "$out" ] || return 0
  while IFS= read -r line; do printf 'WARN %s: %s\n' "$label" "${line:0:220}"; WARNS=$((WARNS + 1)); done <<< "$out"
}

scan "run or job id (15-16 digits)" '(^|[^0-9A-Za-z_.])[0-9]{15,16}([^0-9]|$)'
scan "workspace host" 'dbc-[0-9a-f]{6,}|[A-Za-z0-9-]+\.cloud\.databricks\.com|adb-[0-9]{6,}\.[0-9]+\.azuredatabricks\.net'
scan "personal path" '/Users/[A-Za-z0-9._-]+|/home/[a-z][a-z0-9._-]+/|C:\\Users\\'
scan "personal email domain" 'gmail\.com|outlook\.com|hotmail\.com|icloud\.com'
scan_emails
scan "Fireworks key shape" 'fw_[A-Za-z0-9]{20,}'
scan "sk- key shape" 'sk-[A-Za-z0-9_-]{20,}'
scan "Databricks token shape" 'dapi[0-9a-f]{32}'
scan "private key block" '-----BEGIN [A-Z ]*PRIVATE KEY-----'

for e in ${EXTRA[@]+"${EXTRA[@]}"}; do
  case "$e" in *=*) ;; *) echo "--extra needs label=regex; got: $e" >&2; exit 2 ;; esac
  scan "${e%%=*}" "${e#*=}"
done

# Review by hand: fine where the docs say never to do it, a leak anywhere else.
warn "reads a secret value" '--include-value|include_value'
warn "prints a token" 'databricks auth token'

for f in "${FILES[@]}"; do
  case "$f" in
    *.png|*.jpg|*.jpeg|*.gif|*.webp|*.pdf)
      printf 'WARN image, check by eye (emails, hosts, ids): %s\n' "$f"; WARNS=$((WARNS + 1)) ;;
  esac
done

echo "scan_public: ${#FILES[@]} files, $HITS hit(s), $WARNS to review" >&2
[ "$HITS" -eq 0 ]
