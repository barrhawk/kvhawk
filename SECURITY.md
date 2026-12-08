# Security Policy

## Responsible disclosure

Report vulnerabilities privately via **GitHub Security Advisories** on
[`barrhawk/kvhawk`](https://github.com/barrhawk/kvhawk/security/advisories/new). Do not open public issues for exploitable bugs. Expect an acknowledgement within a few days.

## Secret firewall

`InlineSecretScanner` scans content before it leaves the local machine (briefs, handoffs, MCP output) and redacts credentials (cloud keys, API tokens, PATs, JWTs, PEM/SSH keys, `.env` values). Bypasses, false negatives, and leaks are in scope and high priority.

## Signed images

`.kvimage` artifacts are signed. Verify before mounting:

```bash
kvhawk verify-image path/to/file.kvimage
```

Signature-verification bypasses or tampered images accepted as valid are in scope.

## Out of scope

- Vulnerabilities in third-party dependencies with no KVHawk-specific exploit path (report upstream).
- Attacks requiring prior local root/code execution by the user.
- Model-quality or benchmark disagreements (open a normal issue or research proposal).
