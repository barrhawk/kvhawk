#!/usr/bin/env bash
# Seed the 8 highest-leverage research missions as public GitHub issues.
# DRY-RUN by default: prints the gh commands. Pass --apply to actually create them.
set -euo pipefail

REPO="barrhawk/kvhawk"
DOC="docs/INTERN_RESEARCH_PROPOSALS.md"
APPLY=0
[[ "${1:-}" == "--apply" ]] && APPLY=1

if [[ $APPLY -eq 1 ]] && ! command -v gh >/dev/null; then
  echo "gh CLI not found: https://cli.github.com" >&2; exit 1
fi

# id|title|labels
MISSIONS=(
  "A1|Mission A1: Repo-size token & latency break-even curve (kvhawk brief vs grep+read)|help wanted,good first issue"
  "A5|Mission A5: Cross-hardware 32K/64K/128K real-denominator TTFT break-even matrix|help wanted,enhancement"
  "B1|Mission B1: Secret-firewall adversarial recall/precision suite|help wanted,good first issue"
  "B5|Mission B5: Community Plato's Light spoke zoo (frozen PLS hub leaderboard)|help wanted,enhancement"
  "C1|Mission C1: Cloud CLI token-savings shootout (KVHawk MCP + SKILL.md vs vanilla)|help wanted,good first issue"
  "D1|Mission D1: Tree-sitter AST & call-graph language packs|help wanted,good first issue"
  "E1|Mission E1: Pink-elephant failure baseline on 1B-4B models|help wanted,enhancement"
  "E2|Mission E2: Level-1 .kvnot logit/GBNF basin inhibition + over-allergy gate|help wanted,enhancement"
)

for m in "${MISSIONS[@]}"; do
  IFS='|' read -r id title labels <<<"$m"
  body="Scoped mission ${id} from ${DOC}. Claim it by commenting; ship receipts (scripts/audit_platos_light_receipts.py) and report negative results. See CONTRIBUTING.md."
  cmd=(gh issue create -R "$REPO" --title "$title" --body "$body" --label "$labels")
  if [[ $APPLY -eq 1 ]]; then
    "${cmd[@]}"
  else
    printf '[DRY-RUN]'; printf ' %q' "${cmd[@]}"; printf '\n'
  fi
done
[[ $APPLY -eq 1 ]] || echo "Dry run only. Re-run with --apply to create issues."
